#!/usr/bin/env python3
r"""JT to GLB/STL converter and component mesh diagnostics.

Install: python -m pip install ferrojt numpy trimesh networkx
Usage: python jt_converter.py "C:\path\model.jt" --parts
       python jt_converter.py "C:\path\model.jt" --parts --no-repair
"""
import argparse
import csv
import re
import sys
from collections import defaultdict
from pathlib import Path


def quality(mesh):
    import numpy as np
    edges = mesh.edges_sorted
    _, counts = np.unique(edges, axis=0, return_counts=True)
    return {
        'vertices': len(mesh.vertices), 'triangles': len(mesh.faces),
        'x_mm': round(float(mesh.extents[0]), 4),
        'y_mm': round(float(mesh.extents[1]), 4),
        'z_mm': round(float(mesh.extents[2]), 4),
        'watertight': bool(mesh.is_watertight),
        'winding_consistent': bool(mesh.is_winding_consistent),
        'boundary_edges': int((counts == 1).sum()),
        'nonmanifold_edges': int((counts > 2).sum()),
        'connected_regions': len(mesh.split(only_watertight=False)),
        'degenerate_triangles': int((mesh.area_faces <= 1e-12).sum()),
    }


def weld(mesh, digits):
    """Weld vertices with coordinates equal after rounding to digits decimals.

    Does not fill holes, add faces or alter positions of retained vertices.
    """
    result = mesh.copy()
    result.merge_vertices(digits_vertex=digits)
    return result


def report_pair(name, mesh, output_folder, stem, repair, digits, rows):
    before = quality(mesh)
    print(f"  {name}: {before['x_mm']} x {before['y_mm']} x {before['z_mm']} mm; "
          f"regions={before['connected_regions']}; watertight={before['watertight']}")
    rows.append({'part': name, 'variant': 'original', **before})
    if repair:
        after_mesh = weld(mesh, digits)
        after = quality(after_mesh)
        rows.append({'part': name, 'variant': 'welded', **after})
        print(f"    welded: regions={after['connected_regions']}, "
              f"watertight={after['watertight']}, boundary_edges={after['boundary_edges']}")
        if any(abs(before[k] - after[k]) > 1e-6 for k in ('x_mm', 'y_mm', 'z_mm')):
            print('    WARNING: bounding dimensions changed; inspect welded mesh.')
        after_mesh.export(str(output_folder / (stem + '_welded.stl')))


def main():
    parser = argparse.ArgumentParser(description='JT to GLB/STL with component inspection and optional vertex welding')
    parser.add_argument('input', type=Path)
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--parts', action='store_true', help='Report and export individual component STLs')
    parser.add_argument('--no-repair', action='store_true', help='Disable vertex welding and welded STL copies')
    parser.add_argument('--weld-digits', type=int, default=3,
                        help='Decimal digits used to match coincident coordinates (default 3 for mm)')
    args = parser.parse_args()
    if not 0 <= args.weld_digits <= 9:
        parser.error('--weld-digits must be between 0 and 9')
    source = args.input.expanduser().resolve()
    if not source.is_file() or source.suffix.lower() != '.jt':
        parser.error('Provide an existing .jt file')
    out = (args.output_dir or source.parent).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    try:
        import ferrojt
    except ImportError:
        sys.exit('Install FerroJT: python -m pip install ferrojt')
    model = ferrojt.read(str(source))
    print('Input:', source)
    print('Units:', model.unit, '| Meshes:', model.mesh_count, '| Triangles:', model.triangle_count)
    glb = out / (source.stem + '.glb')
    model.save(str(glb), format='glb')  # preserve original scene hierarchy
    print('GLB:', glb)
    try:
        import numpy as np
        import trimesh
    except ImportError:
        print('STL/diagnostics skipped. Install: python -m pip install numpy trimesh networkx')
        return
    if str(model.unit).lower() not in ('millimeter', 'millimetre', 'mm'):
        print('WARNING: source is not in millimetres; reported coordinates retain source units.')
    buf = model.merged_mesh()
    verts = np.asarray(buf.vertices).reshape(-1, 3)
    faces = np.asarray(buf.indices).reshape(-1, 3)
    if not len(verts) or not len(faces) or faces.min() < 0 or faces.max() >= len(verts):
        raise ValueError('JT mesh has empty or invalid triangle data')
    merged = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
    merged_path = out / (source.stem + '.stl')
    merged.export(str(merged_path))
    print('STL:', merged_path)
    rows = []
    report_pair('FULL ASSEMBLY', merged, out, source.stem, not args.no_repair, args.weld_digits, rows)
    if args.parts:
        scene = trimesh.load(str(glb), force='scene', process=False)
        parents = {child: parent for parent, child, _ in scene.graph.to_edgelist()}
        groups = defaultdict(list)
        for node in scene.graph.nodes_geometry:
            transform, geometry_name = scene.graph[node]
            chain = []
            current = node
            seen = set()
            while current is not None and current not in seen:
                seen.add(current)
                chain.append(str(current))
                current = parents.get(current)
            part = next((n for n in chain if n.lower().endswith('.part')), str(node))
            m = scene.geometry[geometry_name].copy()
            m.apply_transform(transform)
            groups[part].append(m)
        partdir = out / (source.stem + '_parts')
        partdir.mkdir(exist_ok=True)
        print('Individual parts:', len(groups))
        for i, (name, meshes) in enumerate(sorted(groups.items()), 1):
            part_mesh = trimesh.util.concatenate(meshes)
            safe = re.sub(r'[^A-Za-z0-9._-]+', '_', name).strip('._')[:90] or f'part_{i}'
            stem = f'{i:02d}_{safe}'
            part_mesh.export(str(partdir / (stem + '.stl')))
            report_pair(name, part_mesh, partdir, stem, not args.no_repair, args.weld_digits, rows)
        print('Part STL folder:', partdir)
    report = out / (source.stem + '_mesh_quality.csv')
    with report.open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print('Mesh quality CSV:', report)
    print('Note: welding matches rounded coordinates; it does NOT close missing surfaces.')
    print('STL stores no unit metadata; coordinate units:', model.unit)


if __name__ == '__main__':
    main()
