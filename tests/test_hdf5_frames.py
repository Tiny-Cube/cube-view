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
    def test_select_sparse_ids_and_export_each_frames_cell(self):
        with TemporaryDirectory() as directory:
            path = Path(directory)/'test.wren.h5'
            with h5py.File(path, 'w') as h:
                h.attrs['schema'] = 'wren-geometry/1-draft'
                h['frames/id'] = [10, 45]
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
