from functools import lru_cache
from itertools import product
from pathlib import Path
import xml.etree.ElementTree as ET


@lru_cache(maxsize=1)
def load_finger_geometry():
    import numpy as np
    from scipy.spatial.transform import Rotation

    asset = Path(__file__).resolve().parents[1] / 'sim_envs/assets/panda'
    root = ET.parse(asset / 'panda.xml').getroot()
    hand = root.find(".//body[@name='hand']")
    tcp = np.fromstring(hand.find("site[@name='tcp']").get('pos'), sep=' ')
    defaults = {d.get('class'): d.find('geom') for d in root.findall('.//default') if d.find('geom') is not None}
    meshes = {m.get('name', Path(m.get('file')).stem): m for m in root.findall('.//asset/mesh')}
    points, pads = {}, {}
    for side in ('left', 'right'):
        body = hand.find(f"body[@name='{side}_finger']")
        position = np.fromstring(body.get('pos'), sep=' ')
        quat = np.fromstring(body.get('quat', '1 0 0 0'), sep=' ')
        rotation = Rotation.from_quat(quat[[1, 2, 3, 0]]).as_matrix()
        all_points, pad_points = [], []
        for geom in body.findall('geom'):
            cls = geom.get('class')
            if cls == 'visual':
                continue
            attrs = {**defaults[cls].attrib, **geom.attrib}
            if attrs['type'] == 'mesh':
                mesh = meshes[attrs['mesh']]
                path = asset / root.find('compiler').get('meshdir') / mesh.get('file')
                vertices = np.array([list(map(float, line.split()[1:4]))
                                     for line in path.read_text().splitlines() if line.startswith('v ')])
                vertices *= np.fromstring(mesh.get('scale', '1 1 1'), sep=' ')
            elif attrs['type'] == 'box':
                size = np.fromstring(attrs['size'], sep=' ')
                vertices = np.array(list(product((-1, 1), repeat=3))) * size
            else:
                raise ValueError(f'Unsupported Panda finger collision geometry: {attrs}')
            # The current source geoms are unrotated meshes and pad boxes.
            if any(key in attrs for key in ('quat', 'euler', 'axisangle', 'xyaxes', 'zaxis', 'fromto')):
                raise ValueError('Finger geometry source changed: handle geom rotation explicitly')
            vertices += np.fromstring(attrs.get('pos', '0 0 0'), sep=' ')
            vertices = vertices @ rotation.T + position - tcp
            all_points.extend(vertices.tolist())
            if cls.startswith('fingertip_pad_collision_'):
                pad_points.extend(vertices.tolist())
        points[side] = all_points
        pad_array = np.array(pad_points)
        pads[side] = {'min': pad_array.min(axis=0).round(6).tolist(), 'max': pad_array.max(axis=0).round(6).tolist()}
    all_array = np.array(points['left'] + points['right'])
    return {'points_tcp_closed': points, 'description': {
        'frame': 'tcp', 'units': 'metres',
        'source': 'sim_envs/assets/panda/panda.xml and assets/finger_0.obj',
        'pad_collision_bounds_at_zero_finger_displacement': pads,
        'finger_collision_z_range_tcp': [round(float(all_array[:, 2].min()), 6),
                                         round(float(all_array[:, 2].max()), 6)],
        'opening_translation': 'Left finger adds its measured displacement along TCP +y; right adds along -y. '
                               'Bounds describe collision geometry, not guaranteed contact or free space.'}}
