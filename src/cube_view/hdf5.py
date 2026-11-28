"""Frame-indexed access to fixed-topology Wren geometry archives."""
from collections import OrderedDict
from functools import cached_property, lru_cache
from pathlib import Path
import threading

import numpy as np
from .viewer import Molecule, Structure, contacts


class H5Frames:
    def __init__(self, path, initial=None, *, max_cutoff=30., pbc=True):
        try:
            import h5py
        except ImportError as exc:
            raise ValueError('HDF5 input requires h5py; install the hdf5 extra') from exc
        self.path = Path(path)
        self.pbc = pbc
        self.max_cutoff = max_cutoff
        with h5py.File(self.path, 'r') as h:
            schema = h.attrs.get('schema')
            if schema not in ('wren-geometry/1', 'wren-geometry/1-draft', 'wren-geometry/2'):
                raise ValueError('expected a Wren geometry archive')
            self.formal = schema != 'wren-geometry/1-draft'
            self.ids = h['frames/id'][:].tolist()
            self.rows = {frame: i for i, frame in enumerate(self.ids)}
            if not self.ids or len(self.rows) != len(self.ids):
                raise ValueError('frame IDs must be nonempty and unique')
            self.initial = self.ids[-1] if initial is None else initial
            top = h['topology']
            self.mol_ids = top['molecule_id'][:].tolist()
            self.slots = {m: i for i, m in enumerate(self.mol_ids, 1)}
            names, elements = top['atom_name'].asstr()[:], top['element'].asstr()[:]
            self.atoms = [{'name': name, 'serial': int(i)}
                          for name, i in zip(names, top['atom_id'][:], strict=True)]
            n = len(names)
            offsets = top['molecule_offset'][:]
            if (len(self.slots) != len(self.mol_ids) or not self.mol_ids or len(elements) != n
                    or len(offsets) != len(self.mol_ids)+1 or offsets[0] != 0 or offsets[-1] != n
                    or np.any(np.diff(offsets) <= 0) or h['geometry/positions'].shape != (len(self.ids), n, 3)):
                raise ValueError('inconsistent HDF5 molecule offsets or coordinate dimensions')
            self.core = None
            self.saved_rows = {}
            if 'neighbors' in h:
                neighbors = h['neighbors']
                if (schema != 'wren-geometry/2' and 'core_local_atom_numbers_one_based' in neighbors
                        and 'dimer_core_cutoff_angstrom' in neighbors.attrs):
                    self.core = neighbors['core_local_atom_numbers_one_based'][:] - 1
                    self.core_cutoff = float(neighbors.attrs['dimer_core_cutoff_angstrom'])
                    if (not len(self.core) or min(self.core) < 0 or max(self.core) >= min(np.diff(offsets))
                            or not np.isfinite(self.core_cutoff) or self.core_cutoff <= 0):
                        raise ValueError('invalid HDF5 core or dimer cutoff')
                if 'dimer' in neighbors:
                    self.saved_rows = {int(fid): k for k, fid in enumerate(neighbors['frame_id'][:])}
            if self.formal:
                if list(self.saved_rows) != self.ids or len(h['neighbors/frame_id']) != len(self.ids):
                    raise ValueError('neighbor tables must cover every saved frame in order')
                self.mm_cutoffs = {}
                self.monomer_table = 'cluster' if schema == 'wren-geometry/2' else 'monomer'
                for name in ('monomer', 'dimer'):
                    table = neighbors[self.monomer_table if name == 'monomer' else name]
                    self.mm_cutoffs[name] = float(table.attrs.get('mm_cutoff_angstrom',neighbors.attrs['mm_all_atom_cutoff_angstrom']))
                    ptr = table['frame_ptr'][:]
                    if (len(ptr) != len(self.ids)+1 or ptr[0] != 0 or np.any(np.diff(ptr) < 0)
                            or ptr[-1] != len(table['qm_mol_id']) or len(table['mm_ptr']) != ptr[-1]+1):
                        raise ValueError(f'inconsistent {name} frame or MM offsets')
            bonds = top['bonds'][:]
        if bonds.ndim != 2 or bonds.shape[1] != 2 or np.any(bonds < 0) or np.any(bonds >= n):
            raise ValueError('invalid HDF5 bond indices')
        self.parts = []
        for identity, a, b in zip(self.mol_ids, offsets[:-1], offsets[1:], strict=True):
            local = bonds[(bonds[:, 0] >= a) & (bonds[:, 0] < b)] - a
            if np.any(local < 0) or np.any(local >= b-a):
                raise ValueError('HDF5 bond crosses molecule boundaries')
            self.parts.append((slice(a,b), np.arange(a,b), elements[a:b].tolist(), local.tolist(), f'MOL {identity}'))
        self.get = lru_cache(maxsize=2)(self._read)

    def _read(self, frame):
        import h5py
        if frame not in self.rows:
            raise ValueError(f'unknown MD frame {frame}')
        row = self.rows[frame]
        with h5py.File(self.path, 'r') as h:
            xyz = h['geometry/positions'][row].astype(float)
            pbc = h['frames/pbc'][row]
            if self.pbc and np.any(pbc) and not np.all(pbc):
                raise ValueError('partially periodic HDF5 frames are unsupported')
            cell = h['frames/cell'][row].astype(float) if self.pbc and np.all(pbc) else None
        return H5Structure(self, frame, xyz, cell)


class H5Structure(Structure):
    def __init__(self, archive, frame, xyz, cell):
        self.archive = archive
        self.frame, self.cell, self.max_cutoff = frame, cell, archive.max_cutoff
        self.mol_ids, self.slots = archive.mol_ids, archive.slots
        self.data = {'filename': archive.path.name, 'title': f'Frame {frame}', 'atoms': archive.atoms}
        self.bond_source = 'HDF5 topology/bonds'
        self.grouping = 'HDF5 分子编号'
        self.molecules = [Molecule(indices, xyz[span], elements, bonds, label)
                          for span, indices, elements, bonds, label in archive.parts]
        self._dimer_rows = {}
        self._cache, self._lock = OrderedDict(), threading.Lock()

    def metadata(self):
        data = super().metadata()
        for m, identity in zip(data['molecules'], self.mol_ids, strict=True):
            m['id'] = identity
        data['has_dimers'] = self.archive.core is not None or bool(self.archive.saved_rows)
        return data

    @cached_property
    def dimers(self):
        archive = self.archive
        records = []
        if self.frame in archive.saved_rows:
            import h5py
            with h5py.File(archive.path, 'r') as h:
                group = h['neighbors/dimer']
                row = archive.saved_rows[self.frame]
                start, end = group['frame_ptr'][row:row+2]
                for index, ((a,b), image, distance) in enumerate(zip(group['qm_mol_id'][start:end], group['qm_b_image'][start:end],
                                                  group['core_min_angstrom'][start:end], strict=True), int(start)):
                    if self.cell is not None or not any(image):
                        records.append((int(a), int(b), image, float(distance), index))
        elif archive.core is not None:
            points = [m.coordinates[archive.core] for m in self.molecules]
            for i, a in enumerate(self.mol_ids, 1):
                for distance, j, image in contacts(i, points, self.cell, archive.core_cutoff, first=i+1):
                    records.append((a, self.mol_ids[j-1], image, distance, None))
        pairs = {}
        for a, b, image, distance, index in records:
            shift = tuple(map(int, image))
            key = f'{a}_{b}' + ('_img_'+'_'.join(map(str, shift)) if any(shift) else '')
            if key in pairs or a not in self.slots or b not in self.slots:
                raise ValueError('invalid dimer record in archive')
            self._dimer_rows[key] = index
            pairs[key] = {'id':key, 'a':a, 'b':b, 'image':shift, 'core_min_angstrom':distance}
        return pairs

    def _stored_shell(self, kind, identity, cutoff):
        import h5py
        if not self.archive.formal or cutoff > self.archive.mm_cutoffs[kind]:
            return None
        with h5py.File(self.archive.path, 'r') as h:
            table = h['neighbors'][self.archive.monomer_table if kind == 'monomer' else kind]
            if kind == 'monomer':
                frame = self.archive.rows[self.frame]
                start, end = table['frame_ptr'][frame:frame+2]
                rows = np.flatnonzero(table['qm_mol_id'][start:end] == identity)
                if len(rows) != 1:
                    raise ValueError(f'missing or repeated monomer {identity} in frame {self.frame}')
                row = int(start) + int(rows[0])
            else:
                row = self._dimer_rows[identity]
            start, end = table['mm_ptr'][row:row+2]
            records = zip(table['mm_min_angstrom'][start:end], table['mm_mol_id'][start:end],
                          table['mm_image'][start:end], strict=True)
            return sorted((float(d), self.slots[int(m)], tuple(map(int, shift))) for d, m, shift in records
                          if d < cutoff and (self.cell is not None or not any(shift)))

    def dimer_cluster(self, key, cutoff):
        if key not in self.dimers:
            raise ValueError(f'unknown dimer in frame {self.frame}')
        if not np.isfinite(cutoff) or not 0 <= cutoff <= self.max_cutoff:
            raise ValueError(f'cutoff must be between 0 and {self.max_cutoff:g} Å')
        pair = self.dimers[key]
        qm = [(0., self.slots[pair['a']], (0,0,0)), (0., self.slots[pair['b']], pair['image'])]
        selected = self._stored_shell('dimer', key, cutoff)
        if selected is None:
            selected = self._dimer_contacts(qm, cutoff)
        data = self._assemble(key, cutoff, qm, selected)
        data.update(dimer=pair)
        return self._map_ids(data)

    def _dimer_contacts(self, qm, cutoff):
        qm_sites = {(slot,shift) for _,slot,shift in qm}
        distances = {}
        for _, slot, origin in qm:
            for distance, other, offset in self._candidates(slot) if cutoff else ():
                image = tuple(x+y for x,y in zip(origin, offset))
                site = (other, image)
                if distance < cutoff and site not in qm_sites:
                    distances[site] = min(distances.get(site, distance), distance)
        return sorted((d,slot,im) for (slot,im),d in distances.items())

    def cluster(self, center, cutoff):
        if center not in self.slots:
            raise ValueError('unknown molecule ID')
        if not np.isfinite(cutoff) or not 0 <= cutoff <= self.max_cutoff:
            raise ValueError(f'cutoff must be between 0 and {self.max_cutoff:g} Å')
        selected = self._stored_shell('monomer', center, cutoff)
        slot = self.slots[center]
        data = (super().cluster(slot, cutoff) if selected is None
                else self._assemble(slot, cutoff, [(0., slot, (0,0,0))], selected))
        data['center'] = center
        return self._map_ids(data)

    def _map_ids(self, data):
        data['frame'] = self.frame
        for group in data['groups']:
            group['molecule'] = self.mol_ids[group['molecule']-1]
        return data
