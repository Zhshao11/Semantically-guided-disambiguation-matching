import json,sys,platform
import numpy,torch,cv2
p=torch.cuda.get_device_properties(6)
print(json.dumps(dict(python=sys.version,torch=torch.__version__,numpy=numpy.__version__,opencv=cv2.__version__,platform=platform.platform(),
    gpu=p.name,gpu_uuid=str(p.uuid),device='cuda:6',cuda_runtime=torch.version.cuda,
    scope='read-only dependency inventory only; no model/image/optimizer access'),indent=2))
