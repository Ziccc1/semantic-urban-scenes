"""Artificial-array checks for the repository portability overlay."""
import unittest
import numpy as np

from fusion import OFFSETS, center_clipped, road_constraint, weighted_vote
from footprints import exact_pair, project
from topology import path_result


class Smoke(unittest.TestCase):
    def test_frozen_label_vote_and_full_column_center(self):
        tiles=[np.zeros((128,128,16),np.uint8) for _ in OFFSETS]
        for tile in tiles:tile[:,:,4]=6
        center,owners=center_clipped(tiles,OFFSETS)
        vote,_=weighted_vote(tiles,OFFSETS,center)
        np.testing.assert_array_equal(center,vote)
        self.assertTrue((owners>=0).all())
        _,_,trace=road_constraint(center,tiles,OFFSETS,np.zeros((32,32,4),np.uint8),np.zeros((256,256),bool),enabled=True)
        self.assertEqual(trace['replaced_columns'],0)
        with self.assertRaises(ValueError): road_constraint(center,tiles,OFFSETS[:-1],tiles[0],np.zeros((256,256),bool),enabled=True)

    def test_world_footprint_gap(self):
        pose=np.zeros((1,3,4));pose[0,:,:3]=np.eye(3)
        b=[[-25.6,-25.6,-2],[25.6,25.6,1]]
        a=project(pose,b,np.eye(3));pose[0,0,3]=60
        other=project(pose,b,np.eye(3))
        self.assertAlmostEqual(exact_pair(a,other)['gate_gap_m'],8.8)

    def test_four_neighbor_path(self):
        a=np.zeros((8,8,2),bool);a[:,4,0]=1
        r=path_result(a,np.ones_like(a),[[.5,4.5],[7.5,4.5]],[0,8,0,8],[0,0],[1,1])
        self.assertEqual(r['status'],'connected')
        self.assertEqual(r['length_m'],7)


if __name__=='__main__':unittest.main()
