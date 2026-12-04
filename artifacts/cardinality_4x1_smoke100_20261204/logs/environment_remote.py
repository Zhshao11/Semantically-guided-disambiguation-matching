import json,sys,platform
import torch,numpy,cv2
index=6;p=torch.cuda.get_device_properties(index)
print(json.dumps(dict(python=sys.version,torch=torch.__version__,numpy=numpy.__version__,opencv=cv2.__version__,
    platform=platform.platform(),gpu=p.name,gpu_uuid=str(p.uuid),cuda_device=index,cuda_runtime=torch.version.cuda,
    scope='read-only postrun environment inventory; no model/optimizer/image read',main_execution_commit='7347927898355fa93111c886f11c64beb463091d',
    continuation_execution_commit='9d3475959c0bb7a0d1175153656c919e607788a0'),indent=2))
