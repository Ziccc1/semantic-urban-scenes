"""Regression checks for route scoring, mesh bridging, and offline feedback evaluation."""
import unittest

import numpy as np

from feedback_evaluation import replay
from feedback_geometry import joined_road, mesh_arrays, score_endpoints
from feedback_reference import project_ground
from road_repair_geometry import GROUND
from run_feedback_street import reproject


def tile(x, height):
    return {"name": "road", "vertices": np.array([[x, -32, height], [x, -31.75, height],
                                                  [x + .25, -32, height]], dtype=float),
            "faces": np.array([[0, 1, 2]]), "vertex_colors": np.zeros((3, 3))}


class FeedbackGeometryTests(unittest.TestCase):
    def test_named_cross_block_edges_bridge(self):
        old, new = np.full((256, 256), np.nan), np.full((256, 256), np.nan)
        old[0, :2], new[127, :2] = 0., .1
        layout = {"objs": [tile(64, 0), tile(64.25, .1)]}
        _, _, faces, bridges = mesh_arrays(layout, [old, new])
        self.assertEqual(bridges, [2])
        self.assertEqual(len(faces), 4)
        new[127, 1] = np.nan
        self.assertEqual(mesh_arrays(layout, [old, new])[3], [0])

    def test_route_respects_height_and_detects_false_connections(self):
        surface = np.zeros((3, 5))
        pair = {"start": (0, 0), "end": (0, 4), "connected": False}
        self.assertEqual(score_endpoints(surface, [pair])[0]["status"], "false_connection")
        surface[:, 2:] = 2
        self.assertEqual(score_endpoints(surface, [pair])[0]["status"], "correct")
        pair["connected"] = True
        self.assertEqual(score_endpoints(surface, [pair])[0]["status"], "broken")

    def test_forward_region_is_the_only_region_appended(self):
        first = np.ones((256, 256))
        later = np.full((256, 256), 2.)
        later[128:] = 9.
        combined = joined_road([first, later])
        self.assertEqual(combined.shape, (384, 256))
        self.assertTrue((combined[:128] == 2).all())
        self.assertTrue((combined[128:] == 1).all())

    def test_reference_coordinates_do_not_include_the_input(self):
        source = {k: {"data": np.full((256, 256), np.nan)} for k in GROUND}
        source["road"]["data"][0, :2] = 0.
        pose = np.eye(4)
        self.assertEqual(len(project_ground(source, pose, (32, 256))[0]), 0)
        pose[0, 3] = .25
        row, col, height, road = project_ground(source, pose, (32, 256))
        np.testing.assert_array_equal(row, [31, 31])
        np.testing.assert_array_equal(col, [0, 1])
        self.assertTrue(road.all())

    def test_candidate_prefix_distinguishes_selector_from_pool(self):
        def candidate(identifier, missing, length, height):
            return {"id": identifier, "eligible": True,
                    "seam": {"missing_columns": missing, "longest_missing_run_m": length,
                             "road_height_p95_m": height, "crossing_columns": 20},
                    "retention": {"protected_class_change_rate": 0., "protected_height_p95_m": .01}}

        candidates = [candidate("first", 2, .5, .4), candidate("later", 3, .75, .1),
                      candidate("third", 4, 1., .12)]
        first, third = replay("sample", candidates)
        self.assertFalse(first["pool_has_reviewed_candidate"])
        self.assertEqual(third["current_choice"], "first")
        self.assertEqual(third["best_reviewed"], "later")
        self.assertTrue(third["missed_reviewed_candidate"])

    def test_reprojection_rejects_occluded_or_changed_pixels(self):
        camera = {"intrinsic": [[4, 0, 1], [0, 4, 1], [0, 0, 1]], "eye_m": [0, 0, 0],
                  "forward": [1, 0, 0], "right": [0, 1, 0], "down": [0, 0, 1]}
        depth, semantics = np.full((2, 2), 2.), np.zeros((2, 2, 3))
        image = np.arange(12, dtype=np.uint8).reshape(2, 2, 3)
        old_depth = depth.copy()
        old_depth[0, 0] = 1
        old_semantics = semantics.copy()
        old_semantics[0, 1] = 255
        warped, valid = reproject((depth, semantics, camera), (old_depth, old_semantics, camera), image)
        np.testing.assert_array_equal(warped, image)
        np.testing.assert_array_equal(valid, [[False, False], [True, True]])


if __name__ == "__main__":
    unittest.main()
