import sys, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, "/home/nguyen_quoc_hieu/QuantForge/python")
from quantforge.e2e import W4A16GemmAtomic, W4A16GemmF16
o = "decode=true block-tile-n=64 warp-tile-n=16 block-tile-k=128 smem-stages=1 prefetch-distance=1"
W4A16GemmAtomic.build(16, 3584, 3584, 128, 2, pipeline_opts=o, workdir=sys.argv[1] + "/split2")
W4A16GemmF16.build(16, 3584, 3584, 128, pipeline_opts=o, workdir=sys.argv[1] + "/plain")
