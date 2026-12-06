import os

# manual definition
PROJECT_NAMES = 'SemCity'
# Paths are injected by the reproduction entrypoints.  Environment variables
# retain compatibility with the original scripts without committing a local
# machine path to the repository.
SEMKITTI_DATA_PATH = os.environ.get('SEMCITY_SEMKITTI_ROOT', '')
CARLA_DATA_PATH = os.environ.get('SEMCITY_CARLA_ROOT', '')

# auto definition
CARLA_YAML_PATH = os.getcwd() + '/dataset/carla.yaml'
SEMKITTI_YAML_PATH = os.getcwd() + '/dataset/semantic-kitti.yaml'

# manual definition after training
AE_PATH = os.environ.get('SEMCITY_AE_CHECKPOINT', '')
GEN_DIFF_PATH = os.environ.get('SEMCITY_DIFF_CHECKPOINT', '')
SSC_DIFF_PATH = os.environ.get('SEMCITY_SSC_DIFF_CHECKPOINT', '')
