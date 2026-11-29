"""Frame choice must reach the geometry, cell, molecule IDs and XYZ export."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
import unittest
from urllib.error import HTTPError
from urllib.request import urlopen

import numpy as np
try:
    import h5py
except ImportError:
    h5py = None

from cube_view.hdf5 import H5Frames
from cube_view.viewer import make_server


@unittest.skipUnless(h5py, 'requires hdf5 extra')
class FrameSelectorTest(unittest.TestCase):
    def test_fragment_selection_follows_frame_and_applies_triclinic_image(self):
        with TemporaryDirectory() as directory:
            path = Path(directory)/'fragments.h5'
            with h5py.File(path, 'w') as h:
                h.attrs['schema'] = 'wren-geometry/2'
                h['frames/id'] = [10, 45]
                h['frames/pbc'] = np.ones((2, 3), dtype=bool)
                h['frames/cell'] = [[[10,0,0],[2,10,0],[0,0,8]]]*2
                coordinates = np.array([[0,0,0],[0,1,0],[0,2,0],[3,10,0]])
                h['geometry/positions'] = [coordinates, coordinates*2]
                h['topology/molecule_id'] = [7,19]
                h['topology/molecule_offset'] = [0,3,4]
                h['topology/atom_id'] = [10,11,12,20]
                h['topology/atom_name'] = h['topology/element'] = np.array([b'C']*4)
                h['topology/bonds'] = [[0,1],[1,2]]
                h['neighbors/frame_id'] = h['frames/id']
                h['neighbors'].attrs['mm_all_atom_cutoff_angstrom'] = 6.
                cluster = h.create_group('neighbors/cluster')
                cluster['frame_ptr'] = [0,2,4]
                cluster['qm_mol_id'] = [7,19]*2
                cluster['mm_ptr'] = [0]*5
                dimer = h.create_group('neighbors/dimer')
                dimer['frame_ptr'] = [0,0,0]
                dimer['qm_mol_id'] = np.empty((0,2), dtype=int)
                dimer['mm_ptr'] = [0]
                one = h.create_group('neighbors/one_fragment')
                one['id'], one['mol_id'], one['number'] = [8,9,30], [7,7,19], [1,2,1]
                one['atom_ptr'], one['local_atom_numbers_one_based'] = [0,2,4,5], [1,3,2,3,1]
                one['frame_ptr'], one['fragment_id'] = [0,3,4], [8,9,30,9]
                two = h.create_group('neighbors/two_fragment')
                two['frame_ptr'] = [0,2,2]
                two['fragment_id'], two['mol_id'] = [[8,9],[8,30]], [[7,7],[7,19]]
                two['b_image'], two['min_angstrom'] = [[0,0,0],[0,-1,0]], [0.,1.]
                two['same_molecule'] = two['intramolecular'] = [True,False]
            frames = H5Frames(path)
            first, last = frames.get(10), frames.get(45)
            self.assertEqual(list(first.one_fragment), ['8','9','30'])
            self.assertEqual(list(last.one_fragment), ['9'])
            self.assertEqual(last.two_fragment, {})
            one = last.fragment_geometry('one_fragment','9')
            self.assertEqual(one['serials'], [11,12])
            np.testing.assert_allclose(np.diff(one['coordinates'],axis=0), [[0,2,0]])
            overlap = first.fragment_geometry('two_fragment','8_9')
            self.assertEqual(overlap['local_indices'], [1,3,2])
            self.assertEqual(overlap['bonds'], [[0,2],[2,1]])
            key = '8_30_img_0_-1_0'
            pair = first.fragment_geometry('two_fragment',key)
            self.assertEqual(pair['atom_groups'], [0,0,1])
            xyz = np.asarray(pair['coordinates'])
            np.testing.assert_allclose(xyz[2]-xyz[0], [1,0,0])
            self.assertEqual(list(H5Frames(path,pbc=False).get(10).two_fragment), ['8_9'])
            with make_server(first,center=7,cutoff=3.,frames=frames) as server:
                worker = Thread(target=server.serve_forever,daemon=True)
                worker.start()
                base = f'http://127.0.0.1:{server.server_port}/api/'
                try:
                    with urlopen(base+'fragments?frame=45&kind=two_fragment') as response:
                        self.assertEqual(json.load(response), [])
                    with urlopen(base+f'cluster.xyz?frame=10&two_fragment={key}') as response:
                        self.assertIn(f'frame10_two_fragment_{key}.xyz', response.headers['Content-Disposition'])
                        self.assertEqual(response.readline().strip(), b'3')
                    with self.assertRaises(HTTPError) as error:
                        urlopen(base+f'cluster?frame=45&two_fragment={key}')
                    self.assertEqual(error.exception.code, 400)
                finally:
                    server.shutdown()
                    worker.join()

    def test_select_sparse_ids_and_export_each_frames_cell(self):
        with TemporaryDirectory() as directory:
            path = Path(directory)/'test.wren.h5'
            with h5py.File(path, 'w') as h:
                h.attrs['schema'] = 'wren-geometry/1-draft'
                h['frames/id'] = [10, 45]
                h['frames/time_ps'] = [0.5, 2.25]
                h['frames/pbc'] = np.ones((2,3), dtype=bool)
                h['frames/cell'] = [np.eye(3)*10, np.eye(3)*20]
                h['geometry/positions'] = [[[0,0,0],[9,0,0]], [[0,0,0],[8,0,0]]]
                h['topology/molecule_id'] = [7, 19]
                h['topology/molecule_offset'] = [0,1,2]
                h['topology/atom_id'] = [11,25]
                h['topology/atom_name'] = h['topology/element'] = np.array([b'C',b'N'])
                h['topology/bonds'] = np.empty((0,2),dtype=int)
                h['neighbors/core_local_atom_numbers_one_based'] = [1]
                h['neighbors'].attrs['dimer_core_cutoff_angstrom'] = 2.
            frames = H5Frames(path, max_cutoff=4.)
            with make_server(frames.get(45), center=7, cutoff=3., frames=frames) as server:
                worker = Thread(target=server.serve_forever, daemon=True)
                worker.start()
                base = f'http://127.0.0.1:{server.server_port}/api/'
                try:
                    with urlopen(base+'structure') as response:
                        meta = json.load(response)
                    self.assertEqual((meta['frames'], meta['initial_frame']), ([10,45], 45))
                    self.assertEqual(meta['frame_times_ps'], [0.5,2.25])
                    for query, expected in [('?frame=10',1), ('',0), ('?frame=45',0), ('?frame=10',1)]:
                        with urlopen(base+'cluster'+query) as response:
                            body = json.load(response)
                        self.assertEqual(body['neighbor_images'], expected)
                        self.assertEqual(body['frame'], 10 if expected else 45)
                    with urlopen(base+'cluster.xyz?frame=10') as response:
                        self.assertIn('frame10_', response.headers['Content-Disposition'])
                        self.assertIn('HDF5 frame 10', response.read().decode().splitlines()[1])
                    with urlopen(base+'dimers?frame=45') as response:
                        self.assertEqual(json.load(response), [])
                    with urlopen(base+'dimers?frame=10') as response:
                        pair, = json.load(response)
                    self.assertEqual((pair['a'], pair['b'], pair['image']), (7,19,[-1,0,0]))
                    req = f"?frame=10&dimer={pair['id']}&cutoff=3"
                    with urlopen(base+'cluster'+req) as response:
                        body = json.load(response)
                    self.assertEqual((body['central_atoms'],body['qm_groups'],body['neighbor_images']), (2,2,0))
                    self.assertTrue(body['periodic'])
                    self.assertEqual(body['atom_groups'], [0,1])
                    np.testing.assert_allclose(np.diff(body['coordinates'], axis=0), [[-1,0,0]])
                    with urlopen(base+'cluster.xyz'+req) as response:
                        self.assertIn('frame10_cluster_7_19_img_-1_0_0', response.headers['Content-Disposition'])
                    with self.assertRaises(HTTPError) as exc:
                        urlopen(base+'cluster?frame=0')
                    self.assertEqual(exc.exception.code, 400)
                finally:
                    server.shutdown()
                    worker.join()

    def test_formal_archive_reads_saved_mm_for_each_frame_and_type(self):
        from unittest.mock import patch
        with TemporaryDirectory() as directory:
            path = Path(directory)/'geometry.wren.h5'
            with h5py.File(path, 'w') as h:
                h.attrs['schema'] = 'wren-geometry/1'
                h['frames/id'] = [10,45]
                h['frames/pbc'] = np.ones((2,3),dtype=bool)
                h['frames/cell'] = [np.eye(3)*10]*2
                h['geometry/positions'] = [[[0,0,0],[9,0,0],[3,0,0]],[[0,0,0],[5,0,0],[2.5,0,0]]]
                h['topology/molecule_id'] = [7,19,25]
                h['topology/molecule_offset'] = [0,1,2,3]
                h['topology/atom_id'] = [11,25,77]
                h['topology/atom_name'] = h['topology/element'] = np.array([b'C']*3)
                h['topology/bonds'] = np.empty((0,2),dtype=int)
                h['neighbors/frame_id'] = h['frames/id']
                h['neighbors'].attrs['mm_all_atom_cutoff_angstrom'] = 3.5
                m = h.create_group('neighbors/monomer')
                m['frame_ptr'] = [0,3,6]
                m['qm_mol_id'] = [7,19,25]*2
                m['mm_ptr'] = [0,2,3,4,5,6,8]
                m['mm_mol_id'] = [19,25,7,7,25,25,7,19]
                m['mm_image'] = [[-1,0,0],[0,0,0],[1,0,0]]+[[0,0,0]]*5
                m['mm_min_angstrom'] = [1.,3.,1.,3.,2.5,2.5,2.5,2.5]
                d = h.create_group('neighbors/dimer')
                d['frame_ptr'] = [0,1,1]
                d['qm_mol_id'] = [[7,19]]
                d['qm_b_image'] = [[-1,0,0]]
                d['core_min_angstrom'] = [1.]
                d['mm_ptr'] = [0,1]
                d['mm_mol_id'] = [25]
                d['mm_image'] = [[0,0,0]]
                d['mm_min_angstrom'] = [3.]
            frames = H5Frames(path, max_cutoff=5)
            first, last = frames.get(10), frames.get(45)
            with patch.object(first, '_candidates', side_effect=AssertionError('unexpected geometry search')):
                self.assertEqual(first.cluster(7,3)['neighbor_images'],1)
                self.assertEqual(first.cluster(7,3.5)['neighbor_images'],2)
                pair = '7_19_img_-1_0_0'
                self.assertEqual(first.dimer_cluster(pair,3.)['neighbor_images'],0)
                cluster = first.dimer_cluster(pair,3.5)
                self.assertEqual([g['molecule'] for g in cluster['groups']], [7,19,25])
            self.assertEqual(last.dimers,{})
            self.assertEqual(last.cluster(7,3.)['groups'][1]['minimum_distance'],2.5)
            self.assertEqual(first.dimer_cluster(pair,4.)['neighbor_images'],1)
            self.assertEqual(H5Frames(path,pbc=False).get(10).cluster(7,3.5)['neighbor_images'],1)
            # Version 2 records a different search extent for each kind.
            with h5py.File(path,'r+') as h:
                h.attrs['schema'] = 'wren-geometry/2'
                h['neighbors/cluster'] = h['neighbors/monomer']
                h['neighbors/cluster'].attrs['mm_cutoff_angstrom'] = 3.5
                h['neighbors/dimer'].attrs['mm_cutoff_angstrom'] = 3.
            current = H5Frames(path,max_cutoff=5).get(10)
            with patch.object(current,'_candidates',side_effect=AssertionError('unexpected search')):
                self.assertEqual(current.cluster(7,3.5)['neighbor_images'],2)
                self.assertEqual(current.dimer_cluster(pair,3.)['neighbor_images'],0)
            with patch.object(current,'_dimer_contacts', wraps=current._dimer_contacts) as search:
                self.assertEqual(current.dimer_cluster(pair,3.5)['neighbor_images'],1)
                search.assert_called_once()
