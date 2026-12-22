import os
import torch
print(torch.__version__, torch.cuda.is_available(), torch.cuda.device_count(),flush=True)
p=torch.cuda.get_device_properties(0)
print(p,p.uuid,os.environ['CN5_UUIDS'],flush=True)
assert str(p.uuid).lower().removeprefix("gpu-")==os.environ['CN5_UUIDS'].lower().removeprefix("gpu-")
a=torch.ones((128,128),device="cuda",dtype=torch.bfloat16)
assert (a@a).float().mean().item()==128
print('BF16 matmul passed')
