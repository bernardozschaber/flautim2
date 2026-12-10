━━━ Pod: kvol-retinanet-fedbn-dp-main-0 ━━━
[volcanopy] /output   -> /nfs/tmp/bernardozschaber/retinanet-fedbn-dp/output
[volcanopy] /workspace -> /nfs/tmp/bernardozschaber/retinanet-fedbn-dp/input
[volcanopy] Waiting for workdir upload...
[volcanopy] Workdir ready.
Requirement already satisfied: pip in /tmp/venv/lib/python3.11/site-packages (24.0)
Collecting pip
  Downloading pip-26.3-py3-none-any.whl.metadata (4.6 kB)
Requirement already satisfied: setuptools in /tmp/venv/lib/python3.11/site-packages (79.0.1)
Collecting setuptools
  Downloading setuptools-84.2.1-py3-none-any.whl.metadata (6.6 kB)
Collecting wheel
  Downloading wheel-0.48.0-py3-none-any.whl.metadata (2.3 kB)
Collecting packaging>=24.0 (from wheel)
  Downloading packaging-26.4-py3-none-any.whl.metadata (3.5 kB)
Downloading pip-26.3-py3-none-any.whl (2.0 MB)
   ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 2.0/2.0 MB 5.3 MB/s eta 0:00:00
Downloading setuptools-84.2.1-py3-none-any.whl (876 kB)
   ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 876.3/876.3 kB 4.4 MB/s eta 0:00:00
Downloading wheel-0.48.0-py3-none-any.whl (33 kB)
Downloading packaging-26.4-py3-none-any.whl (140 kB)
   ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 140.0/140.0 kB 3.9 MB/s eta 0:00:00
Installing collected packages: setuptools, pip, packaging, wheel
  Attempting uninstall: setuptools
    Found existing installation: setuptools 79.0.1
    Uninstalling setuptools-79.0.1:
      Successfully uninstalled setuptools-79.0.1
  Attempting uninstall: pip
    Found existing installation: pip 24.0
    Uninstalling pip-24.0:
      Successfully uninstalled pip-24.0
Successfully installed packaging-26.4 pip-26.3 setuptools-84.2.1 wheel-0.48.0
[volcanopy] Installing requirements...
Looking in indexes: https://pypi.org/simple, https://download.pytorch.org/whl/cu126
Collecting torch==2.14.1+cu126 (from -r requirements.txt (line 4))
  Downloading torch-2.14.1%2Bcu126-cp311-cp311-manylinux_2_28_x86_64.whl.metadata (37 kB)
Collecting torchvision==0.29.1+cu126 (from -r requirements.txt (line 5))
  Downloading torchvision-0.29.1%2Bcu126-cp311-cp311-manylinux_2_28_x86_64.whl.metadata (5.7 kB)
Collecting numpy (from -r requirements.txt (line 6))
  Downloading numpy-2.4.6-cp311-cp311-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl.metadata (6.6 kB)
Collecting pandas (from -r requirements.txt (line 7))
  Downloading pandas-3.1.2-cp311-cp311-manylinux_2_24_x86_64.manylinux_2_28_x86_64.whl.metadata (16 kB)
Collecting opencv-python-headless (from -r requirements.txt (line 8))
  Downloading opencv_python_headless-5.1.0.95-cp37-abi3-manylinux_2_28_x86_64.whl.metadata (20 kB)
Collecting psutil (from -r requirements.txt (line 10))
  Downloading psutil-7.2.2-cp36-abi3-manylinux2010_x86_64.manylinux_2_12_x86_64.manylinux_2_28_x86_64.whl.metadata (22 kB)
Collecting nvidia-ml-py (from -r requirements.txt (line 11))
  Downloading nvidia_ml_py-13.615.71-py3-none-any.whl.metadata (9.7 kB)
Collecting codecarbon (from -r requirements.txt (line 12))
  Downloading codecarbon-3.3.3-py3-none-any.whl.metadata (13 kB)
Collecting opacus==1.6.0 (from -r requirements.txt (line 14))
  Downloading opacus-1.6.0-py3-none-any.whl.metadata (8.8 kB)
Collecting filelock (from torch==2.14.1+cu126->-r requirements.txt (line 4))
  Downloading filelock-4.4.1-py3-none-any.whl.metadata (2.3 kB)
Collecting typing-extensions>=4.10.0 (from torch==2.14.1+cu126->-r requirements.txt (line 4))
  Downloading typing_extensions-4.16.0-py3-none-any.whl.metadata (3.3 kB)
Requirement already satisfied: setuptools>=77.0.3 in /tmp/venv/lib/python3.11/site-packages (from torch==2.14.1+cu126->-r requirements.txt (line 4)) (84.2.1)
Collecting sympy>=1.13.3 (from torch==2.14.1+cu126->-r requirements.txt (line 4))
  Downloading sympy-1.14.0-py3-none-any.whl.metadata (12 kB)
Collecting networkx>=2.5.1 (from torch==2.14.1+cu126->-r requirements.txt (line 4))
  Downloading networkx-3.6.1-py3-none-any.whl.metadata (6.8 kB)
Collecting jinja2 (from torch==2.14.1+cu126->-r requirements.txt (line 4))
  Downloading jinja2-3.1.6-py3-none-any.whl.metadata (2.9 kB)
Collecting fsspec>=0.8.5 (from torch==2.14.1+cu126->-r requirements.txt (line 4))
  Downloading fsspec-2026.9.0-py3-none-any.whl.metadata (10 kB)
Collecting cuda-toolkit==12.6.3 (from cuda-toolkit[cublas,cudart,cufft,cufile,cupti,curand,cusolver,cusparse,nvrtc,nvtx]==12.6.3; platform_system == "Linux"->torch==2.14.1+cu126->-r requirements.txt (line 4))
  Downloading cuda_toolkit-12.6.3-py2.py3-none-any.whl (2.3 kB)
Collecting cuda-bindings<13,>=12.9.4 (from torch==2.14.1+cu126->-r requirements.txt (line 4))
  Downloading cuda_bindings-12.9.11-cp311-cp311-manylinux_2_24_x86_64.manylinux_2_28_x86_64.whl.metadata (2.5 kB)
Collecting nvidia-cudnn-cu12==9.10.2.21 (from torch==2.14.1+cu126->-r requirements.txt (line 4))
  Downloading nvidia_cudnn_cu12-9.10.2.21-py3-none-manylinux_2_27_x86_64.whl (706.8 MB)
     ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━╸ 699.7/706.8 MB 16.3 MB/s eta 0:00:01
  WARNING: Connection interrupted while downloading.
  WARNING: Attempting to resume incomplete download (699.7 MB/706.8 MB, attempt 1)
  Resuming download nvidia_cudnn_cu12-9.10.2.21-py3-none-manylinux_2_27_x86_64.whl (699.7 MB/706.8 MB)
     ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 706.8/706.8 MB 11.5 MB/s  0:00:00
Collecting nvidia-cusparselt-cu12==0.7.1 (from torch==2.14.1+cu126->-r requirements.txt (line 4))
  Downloading nvidia_cusparselt_cu12-0.7.1-py3-none-manylinux2014_x86_64.whl (287.2 MB)
     ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 287.2/287.2 MB 23.6 MB/s  0:00:12
Collecting nvidia-nccl-cu12==2.29.3 (from torch==2.14.1+cu126->-r requirements.txt (line 4))
  Downloading nvidia_nccl_cu12-2.29.3-py3-none-manylinux_2_18_x86_64.whl (289.8 MB)
     ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 289.8/289.8 MB 19.5 MB/s  0:00:14
Collecting nvidia-nvshmem-cu12==3.4.5 (from torch==2.14.1+cu126->-r requirements.txt (line 4))
  Downloading nvidia_nvshmem_cu12-3.4.5-py3-none-manylinux2014_x86_64.manylinux_2_17_x86_64.whl (139.1 MB)
     ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 139.1/139.1 MB 3.3 MB/s  0:00:31
Collecting nvidia-nvjitlink-cu12<13,>=12.6.85 (from torch==2.14.1+cu126->-r requirements.txt (line 4))
  Downloading nvidia_nvjitlink_cu12-12.9.86-py3-none-manylinux2010_x86_64.manylinux_2_12_x86_64.whl (39.7 MB)
     ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 39.7/39.7 MB 18.6 MB/s  0:00:02
Collecting triton~=3.8.0 (from torch==2.14.1+cu126->-r requirements.txt (line 4))
  Downloading triton-3.8.0-cp311-cp311-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl.metadata (978 bytes)
Collecting pillow!=8.3.*,>=5.3.0 (from torchvision==0.29.1+cu126->-r requirements.txt (line 5))
  Downloading pillow-13.0.0-cp311-cp311-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl.metadata (9.1 kB)
Collecting scipy>=1.2 (from opacus==1.6.0->-r requirements.txt (line 14))
  Downloading scipy-1.17.1-cp311-cp311-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl.metadata (62 kB)
Collecting opt-einsum>=3.3.0 (from opacus==1.6.0->-r requirements.txt (line 14))
  Downloading opt_einsum-3.4.0-py3-none-any.whl.metadata (6.3 kB)
Collecting nvidia-cublas-cu12==12.6.4.1.* (from cuda-toolkit[cublas,cudart,cufft,cufile,cupti,curand,cusolver,cusparse,nvrtc,nvtx]==12.6.3; platform_system == "Linux"->torch==2.14.1+cu126->-r requirements.txt (line 4))
  Downloading nvidia_cublas_cu12-12.6.4.1-py3-none-manylinux2014_x86_64.manylinux_2_17_x86_64.whl (393.1 MB)
     ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 393.1/393.1 MB 29.0 MB/s  0:00:13
Collecting nvidia-cuda-runtime-cu12==12.6.77.* (from cuda-toolkit[cublas,cudart,cufft,cufile,cupti,curand,cusolver,cusparse,nvrtc,nvtx]==12.6.3; platform_system == "Linux"->torch==2.14.1+cu126->-r requirements.txt (line 4))
  Downloading nvidia_cuda_runtime_cu12-12.6.77-py3-none-manylinux2014_x86_64.manylinux_2_17_x86_64.whl (897 kB)
     ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 897.7/897.7 kB 22.9 MB/s  0:00:00
Collecting nvidia-cufft-cu12==11.3.0.4.* (from cuda-toolkit[cublas,cudart,cufft,cufile,cupti,curand,cusolver,cusparse,nvrtc,nvtx]==12.6.3; platform_system == "Linux"->torch==2.14.1+cu126->-r requirements.txt (line 4))
  Downloading nvidia_cufft_cu12-11.3.0.4-py3-none-manylinux2014_x86_64.manylinux_2_17_x86_64.whl (200.2 MB)
     ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 200.2/200.2 MB 27.2 MB/s  0:00:07
Collecting nvidia-cufile-cu12==1.11.1.6.* (from cuda-toolkit[cublas,cudart,cufft,cufile,cupti,curand,cusolver,cusparse,nvrtc,nvtx]==12.6.3; platform_system == "Linux"->torch==2.14.1+cu126->-r requirements.txt (line 4))
  Downloading nvidia_cufile_cu12-1.11.1.6-py3-none-manylinux2014_x86_64.manylinux_2_17_x86_64.whl (1.1 MB)
     ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 1.1/1.1 MB 31.4 MB/s  0:00:00
Collecting nvidia-cuda-cupti-cu12==12.6.80.* (from cuda-toolkit[cublas,cudart,cufft,cufile,cupti,curand,cusolver,cusparse,nvrtc,nvtx]==12.6.3; platform_system == "Linux"->torch==2.14.1+cu126->-r requirements.txt (line 4))
  Downloading nvidia_cuda_cupti_cu12-12.6.80-py3-none-manylinux2014_x86_64.manylinux_2_17_x86_64.whl (8.9 MB)
     ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 8.9/8.9 MB 31.7 MB/s  0:00:00
Collecting nvidia-curand-cu12==10.3.7.77.* (from cuda-toolkit[cublas,cudart,cufft,cufile,cupti,curand,cusolver,cusparse,nvrtc,nvtx]==12.6.3; platform_system == "Linux"->torch==2.14.1+cu126->-r requirements.txt (line 4))
  Downloading nvidia_curand_cu12-10.3.7.77-py3-none-manylinux2014_x86_64.manylinux_2_17_x86_64.whl (56.3 MB)
     ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 56.3/56.3 MB 33.3 MB/s  0:00:01
Collecting nvidia-cusolver-cu12==11.7.1.2.* (from cuda-toolkit[cublas,cudart,cufft,cufile,cupti,curand,cusolver,cusparse,nvrtc,nvtx]==12.6.3; platform_system == "Linux"->torch==2.14.1+cu126->-r requirements.txt (line 4))
  Downloading nvidia_cusolver_cu12-11.7.1.2-py3-none-manylinux2014_x86_64.manylinux_2_17_x86_64.whl (158.2 MB)
     ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 158.2/158.2 MB 24.0 MB/s  0:00:06
Collecting nvidia-cusparse-cu12==12.5.4.2.* (from cuda-toolkit[cublas,cudart,cufft,cufile,cupti,curand,cusolver,cusparse,nvrtc,nvtx]==12.6.3; platform_system == "Linux"->torch==2.14.1+cu126->-r requirements.txt (line 4))
  Downloading nvidia_cusparse_cu12-12.5.4.2-py3-none-manylinux2014_x86_64.manylinux_2_17_x86_64.whl (216.6 MB)
     ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 216.6/216.6 MB 7.7 MB/s  0:00:28
Collecting nvidia-cuda-nvrtc-cu12==12.6.85.* (from cuda-toolkit[cublas,cudart,cufft,cufile,cupti,curand,cusolver,cusparse,nvrtc,nvtx]==12.6.3; platform_system == "Linux"->torch==2.14.1+cu126->-r requirements.txt (line 4))
  Downloading nvidia_cuda_nvrtc_cu12-12.6.85-py3-none-manylinux2010_x86_64.manylinux_2_12_x86_64.whl (23.6 MB)
     ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 23.6/23.6 MB 24.0 MB/s  0:00:00
Collecting nvidia-nvtx-cu12==12.6.77.* (from cuda-toolkit[cublas,cudart,cufft,cufile,cupti,curand,cusolver,cusparse,nvrtc,nvtx]==12.6.3; platform_system == "Linux"->torch==2.14.1+cu126->-r requirements.txt (line 4))
  Downloading nvidia_nvtx_cu12-12.6.77-py3-none-manylinux2014_x86_64.manylinux_2_17_x86_64.whl (89 kB)
Collecting cuda-pathfinder~=1.1 (from cuda-bindings<13,>=12.9.4->torch==2.14.1+cu126->-r requirements.txt (line 4))
  Downloading cuda_pathfinder-1.9.1-py3-none-any.whl.metadata (1.9 kB)
Collecting python-dateutil>=2.9.0 (from pandas->-r requirements.txt (line 7))
  Downloading python_dateutil-4.0.0-py3-none-any.whl.metadata (7.3 kB)
Collecting arrow (from codecarbon->-r requirements.txt (line 12))
  Downloading arrow-1.4.0-py3-none-any.whl.metadata (7.7 kB)
Collecting authlib>=1.2.1 (from codecarbon->-r requirements.txt (line 12))
  Downloading authlib-1.9.11-py2.py3-none-any.whl.metadata (10 kB)
Collecting joserfc>=1.0.0 (from codecarbon->-r requirements.txt (line 12))
  Downloading joserfc-1.8.0-py3-none-any.whl.metadata (3.1 kB)
Collecting click (from codecarbon->-r requirements.txt (line 12))
  Downloading click-8.5.1-py3-none-any.whl.metadata (2.6 kB)
Collecting prometheus_client (from codecarbon->-r requirements.txt (line 12))
  Downloading prometheus_client-0.26.0-py3-none-any.whl.metadata (2.1 kB)
Collecting py-cpuinfo (from codecarbon->-r requirements.txt (line 12))
  Downloading py_cpuinfo-9.0.0-py3-none-any.whl.metadata (794 bytes)
Collecting pydantic<3.0.0,>=2.0.0 (from codecarbon->-r requirements.txt (line 12))
  Downloading pydantic-2.14.4-py3-none-any.whl.metadata (143 kB)
Collecting rapidfuzz (from codecarbon->-r requirements.txt (line 12))
  Downloading rapidfuzz-3.14.7-cp311-cp311-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl.metadata (12 kB)
Collecting requests (from codecarbon->-r requirements.txt (line 12))
  Downloading requests-2.34.2-py3-none-any.whl.metadata (4.8 kB)
Collecting questionary (from codecarbon->-r requirements.txt (line 12))
  Downloading questionary-2.1.1-py3-none-any.whl.metadata (5.4 kB)
Collecting rich (from codecarbon->-r requirements.txt (line 12))
  Downloading rich-15.0.0-py3-none-any.whl.metadata (18 kB)
Collecting typer (from codecarbon->-r requirements.txt (line 12))
  Downloading typer-0.29.3-py3-none-any.whl.metadata (16 kB)
Collecting pycountry (from codecarbon->-r requirements.txt (line 12))
  Downloading pycountry-26.2.16-py3-none-any.whl.metadata (12 kB)
Collecting annotated-types>=0.6.0 (from pydantic<3.0.0,>=2.0.0->codecarbon->-r requirements.txt (line 12))
  Downloading annotated_types-0.8.0-py3-none-any.whl.metadata (15 kB)
Collecting pydantic-core==2.50.5 (from pydantic<3.0.0,>=2.0.0->codecarbon->-r requirements.txt (line 12))
  Downloading pydantic_core-2.50.5-cp311-cp311-manylinux2014_x86_64.manylinux_2_17_x86_64.whl.metadata (6.6 kB)
Collecting typing-inspection>=0.4.4 (from pydantic<3.0.0,>=2.0.0->codecarbon->-r requirements.txt (line 12))
  Downloading typing_inspection-0.4.5-py3-none-any.whl.metadata (2.6 kB)
Collecting cryptography>=45.0.1 (from authlib>=1.2.1->codecarbon->-r requirements.txt (line 12))
  Downloading cryptography-51.0.1-cp311-abi3-manylinux_2_34_x86_64.whl.metadata (4.5 kB)
Collecting cffi>=2.0.0 (from cryptography>=45.0.1->authlib>=1.2.1->codecarbon->-r requirements.txt (line 12))
  Downloading cffi-2.1.1-cp311-cp311-manylinux2014_x86_64.manylinux_2_17_x86_64.whl.metadata (2.5 kB)
Collecting pycparser (from cffi>=2.0.0->cryptography>=45.0.1->authlib>=1.2.1->codecarbon->-r requirements.txt (line 12))
  Downloading pycparser-3.12-py3-none-any.whl.metadata (9.7 kB)
Collecting tzdata (from python-dateutil>=2.9.0->pandas->-r requirements.txt (line 7))
  Downloading tzdata-2026.6-py2.py3-none-any.whl.metadata (1.4 kB)
Collecting mpmath<1.4,>=1.1.0 (from sympy>=1.13.3->torch==2.14.1+cu126->-r requirements.txt (line 4))
  Downloading mpmath-1.3.0-py3-none-any.whl.metadata (8.6 kB)
Collecting MarkupSafe>=2.0 (from jinja2->torch==2.14.1+cu126->-r requirements.txt (line 4))
  Downloading markupsafe-3.0.4-cp311-cp311-manylinux2014_x86_64.manylinux_2_17_x86_64.manylinux_2_28_x86_64.whl.metadata (2.7 kB)
Collecting prompt_toolkit<4.0,>=2.0 (from questionary->codecarbon->-r requirements.txt (line 12))
  Downloading prompt_toolkit-3.0.53-py3-none-any.whl.metadata (6.4 kB)
Collecting wcwidth>=0.1.4 (from prompt_toolkit<4.0,>=2.0->questionary->codecarbon->-r requirements.txt (line 12))
  Downloading wcwidth-0.9.6-cp310-abi3-manylinux2014_x86_64.manylinux_2_17_x86_64.whl.metadata (26 kB)
Collecting charset_normalizer<4,>=2 (from requests->codecarbon->-r requirements.txt (line 12))
  Downloading charset_normalizer-3.5.3-cp311-cp311-manylinux1_x86_64.manylinux_2_28_x86_64.manylinux_2_5_x86_64.whl.metadata (43 kB)
Collecting idna<4,>=2.5 (from requests->codecarbon->-r requirements.txt (line 12))
  Downloading idna-3.21-py3-none-any.whl.metadata (7.2 kB)
Collecting urllib3<3,>=1.26 (from requests->codecarbon->-r requirements.txt (line 12))
  Downloading urllib3-2.8.0-py3-none-any.whl.metadata (7.4 kB)
Collecting certifi>=2023.5.7 (from requests->codecarbon->-r requirements.txt (line 12))
  Downloading certifi-2026.11.20-py3-none-any.whl.metadata (2.5 kB)
Collecting markdown-it-py>=2.2.0 (from rich->codecarbon->-r requirements.txt (line 12))
  Downloading markdown_it_py-4.3.0-py3-none-any.whl.metadata (7.9 kB)
Collecting pygments<3.0.0,>=2.13.0 (from rich->codecarbon->-r requirements.txt (line 12))
  Downloading pygments-2.21.0-py3-none-any.whl.metadata (2.5 kB)
Collecting mdurl~=0.1 (from markdown-it-py>=2.2.0->rich->codecarbon->-r requirements.txt (line 12))
  Downloading mdurl-0.1.2-py3-none-any.whl.metadata (1.6 kB)
Collecting shellingham>=1.3.0 (from typer->codecarbon->-r requirements.txt (line 12))
  Downloading shellingham-1.5.4-py2.py3-none-any.whl.metadata (3.5 kB)
Collecting annotated-doc>=0.0.2 (from typer->codecarbon->-r requirements.txt (line 12))
  Downloading annotated_doc-0.0.7-py3-none-any.whl.metadata (6.4 kB)
Downloading torch-2.14.1%2Bcu126-cp311-cp311-manylinux_2_28_x86_64.whl (869.1 MB)
   ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 869.1/869.1 MB 30.5 MB/s  0:00:19
Downloading torchvision-0.29.1%2Bcu126-cp311-cp311-manylinux_2_28_x86_64.whl (7.2 MB)
   ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 7.2/7.2 MB 19.1 MB/s  0:00:00
Downloading opacus-1.6.0-py3-none-any.whl (308 kB)
Downloading cuda_bindings-12.9.11-cp311-cp311-manylinux_2_24_x86_64.manylinux_2_28_x86_64.whl (6.0 MB)
   ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 6.0/6.0 MB 12.1 MB/s  0:00:00
Downloading cuda_pathfinder-1.9.1-py3-none-any.whl (63 kB)
Downloading triton-3.8.0-cp311-cp311-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl (246.8 MB)
   ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 246.8/246.8 MB 59.5 MB/s  0:00:04
Downloading numpy-2.4.6-cp311-cp311-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl (16.9 MB)
   ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 16.9/16.9 MB 21.7 MB/s  0:00:00
Downloading pandas-3.1.2-cp311-cp311-manylinux_2_24_x86_64.manylinux_2_28_x86_64.whl (12.4 MB)
   ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 12.4/12.4 MB 13.3 MB/s  0:00:00
Downloading opencv_python_headless-5.1.0.95-cp37-abi3-manylinux_2_28_x86_64.whl (63.7 MB)
   ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 63.7/63.7 MB 10.0 MB/s  0:00:06
Downloading psutil-7.2.2-cp36-abi3-manylinux2010_x86_64.manylinux_2_12_x86_64.manylinux_2_28_x86_64.whl (155 kB)
Downloading nvidia_ml_py-13.615.71-py3-none-any.whl (58 kB)
Downloading codecarbon-3.3.3-py3-none-any.whl (433 kB)
Downloading pydantic-2.14.4-py3-none-any.whl (494 kB)
Downloading pydantic_core-2.50.5-cp311-cp311-manylinux2014_x86_64.manylinux_2_17_x86_64.whl (2.3 MB)
   ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 2.3/2.3 MB 4.4 MB/s  0:00:00
Downloading annotated_types-0.8.0-py3-none-any.whl (13 kB)
Downloading authlib-1.9.11-py2.py3-none-any.whl (267 kB)
Downloading cryptography-51.0.1-cp311-abi3-manylinux_2_34_x86_64.whl (4.9 MB)
   ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 4.9/4.9 MB 6.1 MB/s  0:00:00
Downloading cffi-2.1.1-cp311-cp311-manylinux2014_x86_64.manylinux_2_17_x86_64.whl (217 kB)
Downloading fsspec-2026.9.0-py3-none-any.whl (221 kB)
Downloading joserfc-1.8.0-py3-none-any.whl (73 kB)
Downloading networkx-3.6.1-py3-none-any.whl (2.1 MB)
   ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 2.1/2.1 MB 4.5 MB/s  0:00:00
Downloading opt_einsum-3.4.0-py3-none-any.whl (71 kB)
Downloading pillow-13.0.0-cp311-cp311-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl (7.1 MB)
   ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 7.1/7.1 MB 18.1 MB/s  0:00:00
Downloading python_dateutil-4.0.0-py3-none-any.whl (92 kB)
Downloading scipy-1.17.1-cp311-cp311-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl (35.3 MB)
   ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 35.3/35.3 MB 19.8 MB/s  0:00:01
Downloading sympy-1.14.0-py3-none-any.whl (6.3 MB)
   ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 6.3/6.3 MB 19.2 MB/s  0:00:00
Downloading mpmath-1.3.0-py3-none-any.whl (536 kB)
   ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 536.2/536.2 kB 15.0 MB/s  0:00:00
Downloading typing_extensions-4.16.0-py3-none-any.whl (45 kB)
Downloading typing_inspection-0.4.5-py3-none-any.whl (14 kB)
Downloading arrow-1.4.0-py3-none-any.whl (68 kB)
Downloading click-8.5.1-py3-none-any.whl (126 kB)
Downloading filelock-4.4.1-py3-none-any.whl (245 kB)
Downloading jinja2-3.1.6-py3-none-any.whl (134 kB)
Downloading markupsafe-3.0.4-cp311-cp311-manylinux2014_x86_64.manylinux_2_17_x86_64.manylinux_2_28_x86_64.whl (22 kB)
Downloading prometheus_client-0.26.0-py3-none-any.whl (64 kB)
Downloading py_cpuinfo-9.0.0-py3-none-any.whl (22 kB)
Downloading pycountry-26.2.16-py3-none-any.whl (8.0 MB)
   ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 8.0/8.0 MB 20.4 MB/s  0:00:00
Downloading pycparser-3.12-py3-none-any.whl (62 kB)
Downloading questionary-2.1.1-py3-none-any.whl (36 kB)
Downloading prompt_toolkit-3.0.53-py3-none-any.whl (392 kB)
Downloading wcwidth-0.9.6-cp310-abi3-manylinux2014_x86_64.manylinux_2_17_x86_64.whl (827 kB)
   ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 827.3/827.3 kB 16.3 MB/s  0:00:00
Downloading rapidfuzz-3.14.7-cp311-cp311-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl (3.2 MB)
   ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 3.2/3.2 MB 14.6 MB/s  0:00:00
Downloading requests-2.34.2-py3-none-any.whl (73 kB)
Downloading charset_normalizer-3.5.3-cp311-cp311-manylinux1_x86_64.manylinux_2_28_x86_64.manylinux_2_5_x86_64.whl (263 kB)
Downloading idna-3.21-py3-none-any.whl (69 kB)
Downloading urllib3-2.8.0-py3-none-any.whl (135 kB)
Downloading certifi-2026.11.20-py3-none-any.whl (127 kB)
Downloading rich-15.0.0-py3-none-any.whl (310 kB)
Downloading pygments-2.21.0-py3-none-any.whl (1.3 MB)
   ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 1.3/1.3 MB 16.1 MB/s  0:00:00
Downloading markdown_it_py-4.3.0-py3-none-any.whl (96 kB)
Downloading mdurl-0.1.2-py3-none-any.whl (10.0 kB)
Downloading typer-0.29.3-py3-none-any.whl (121 kB)
Downloading annotated_doc-0.0.7-py3-none-any.whl (5.3 kB)
Downloading shellingham-1.5.4-py2.py3-none-any.whl (9.8 kB)
Downloading tzdata-2026.6-py2.py3-none-any.whl (348 kB)
Installing collected packages: py-cpuinfo, nvidia-ml-py, nvidia-cusparselt-cu12, mpmath, cuda-toolkit, wcwidth, urllib3, tzdata, typing-extensions, triton, sympy, shellingham, rapidfuzz, pygments, pycparser, pycountry, psutil, prometheus_client, pillow, opt-einsum, nvidia-nvtx-cu12, nvidia-nvshmem-cu12, nvidia-nvjitlink-cu12, nvidia-nccl-cu12, nvidia-curand-cu12, nvidia-cufile-cu12, nvidia-cuda-runtime-cu12, nvidia-cuda-nvrtc-cu12, nvidia-cuda-cupti-cu12, nvidia-cublas-cu12, numpy, networkx, mdurl, MarkupSafe, idna, fsspec, filelock, cuda-pathfinder, click, charset_normalizer, certifi, annotated-types, annotated-doc, typing-inspection, scipy, requests, python-dateutil, pydantic-core, prompt_toolkit, opencv-python-headless, nvidia-cusparse-cu12, nvidia-cufft-cu12, nvidia-cudnn-cu12, markdown-it-py, jinja2, cuda-bindings, cffi, rich, questionary, pydantic, pandas, nvidia-cusolver-cu12, cryptography, arrow, typer, joserfc, torch, authlib, torchvision, opacus, codecarbon

Successfully installed MarkupSafe-3.0.4 annotated-doc-0.0.7 annotated-types-0.8.0 arrow-1.4.0 authlib-1.9.11 certifi-2026.11.20 cffi-2.1.1 charset_normalizer-3.5.3 click-8.5.1 codecarbon-3.3.3 cryptography-51.0.1 cuda-bindings-12.9.11 cuda-pathfinder-1.9.1 cuda-toolkit-12.6.3 filelock-4.4.1 fsspec-2026.9.0 idna-3.21 jinja2-3.1.6 joserfc-1.8.0 markdown-it-py-4.3.0 mdurl-0.1.2 mpmath-1.3.0 networkx-3.6.1 numpy-2.4.6 nvidia-cublas-cu12-12.6.4.1 nvidia-cuda-cupti-cu12-12.6.80 nvidia-cuda-nvrtc-cu12-12.6.85 nvidia-cuda-runtime-cu12-12.6.77 nvidia-cudnn-cu12-9.10.2.21 nvidia-cufft-cu12-11.3.0.4 nvidia-cufile-cu12-1.11.1.6 nvidia-curand-cu12-10.3.7.77 nvidia-cusolver-cu12-11.7.1.2 nvidia-cusparse-cu12-12.5.4.2 nvidia-cusparselt-cu12-0.7.1 nvidia-ml-py-13.615.71 nvidia-nccl-cu12-2.29.3 nvidia-nvjitlink-cu12-12.9.86 nvidia-nvshmem-cu12-3.4.5 nvidia-nvtx-cu12-12.6.77 opacus-1.6.0 opencv-python-headless-5.1.0.95 opt-einsum-3.4.0 pandas-3.1.2 pillow-13.0.0 prometheus_client-0.26.0 prompt_toolkit-3.0.53 psutil-7.2.2 py-cpuinfo-9.0.0 pycountry-26.2.16 pycparser-3.12 pydantic-2.14.4 pydantic-core-2.50.5 pygments-2.21.0 python-dateutil-4.0.0 questionary-2.1.1 rapidfuzz-3.14.7 requests-2.34.2 rich-15.0.0 scipy-1.17.1 shellingham-1.5.4 sympy-1.14.0 torch-2.14.1+cu126 torchvision-0.29.1+cu126 triton-3.8.0 typer-0.29.3 typing-extensions-4.16.0 typing-inspection-0.4.5 tzdata-2026.6 urllib3-2.8.0 wcwidth-0.9.6
[volcanopy] Running custom command...
[volcanopy] stdout/stderr também sendo gravado em /output/output.txt
[RTN] rtn/run > experimento federado: retinanet-fedbn
[RTN] rtn/run > threads do torch: 112 -> 6 (cota de CPU do pod: 6)
[RTN] rtn/run > workers do DataLoader de treino: 4 (auto: CPUs da cota - 2, max 8)
[RTN] rtn/run > ambiente | python=3.11.18 torch=2.14.1+cu126 cuda=True cwd=/nfs/tmp/bernardozschaber/retinanet-fedbn-dp/input codigo=/nfs/tmp/bernardozschaber/retinanet-fedbn-dp/input output=/output
[RTN] rtn/run > gpu: NVIDIA H200 MIG 1g.18gb; VRAM livre=15.9/16.0 GiB
[RTN] rtn/run > cpu: os.cpu_count=224, afinidade=224, cgroup cpu.max=600000 100000, torch threads=6
[RTN] rtn/run > variaveis RETINA_*: {'RETINA_CROPS_PER_IMAGE': '1', 'RETINA_DP': '1', 'RETINA_FL_EPOCAS_LOCAIS': '8', 'RETINA_FL_ESTRATEGIA': 'fedbn', 'RETINA_OPTUNA_TIMEOUT_HOURS': '24'}
[RTN] rtn/run > hiperparametros (optunaFocalF1 trial 9): {"trainable_layers": 5, "warmup_steps": 300, "learning_rate": 0.0019415041246955004, "momentum": 0.9481744067950815, "weight_decay": 0.0003462732784236152, "grad_clip": 5.0, "batch_size": 4, "focal_alpha": 0.6, "focal_gamma": 1.5, "fg_iou": 0.4, "nms_thresh": 0.3, "merge_nms": 0.25}
[RTN] INICIO: construcao do Dataset
[RTN] rtn/dados > inicializando o dataset de bacilos
[RTN] rtn/dados > configuracao: tile_size=640, tile_overlap=128, crops_por_imagem=1, batch_size=4, num_workers=4, shuffle=True, semente=42, max_images=todas
[RTN] INICIO: localizar o dataset no disco
[RTN] rtn/dados > procurando o dataset a partir de: /nfs/tmp/bernardozschaber/retinanet-fedbn-dp/input/Dataset
[RTN] rtn/dados >   diretorio existe: /nfs | 2 item(ns): .migracao, tmp
[RTN] rtn/dados >   diretorio existe: /nfs/tmp | 39 item(ns): abraao-couto, allana-tavares, ana-teste, arthur-faria, beatriz@fl, bernardoloeseramaral, bernardozschaber, beto-teste ...
[RTN] rtn/dados >   diretorio existe: /nfs/tmp/bernardozschaber | 48 item(ns): .keep, 1111111, 1again, 22222222, 2again, 333333333, 3again, 4444444 ...
[RTN] rtn/dados >   diretorio existe: /nfs/tmp/bernardozschaber/retinanet-fedbn-dp | 2 item(ns): input, output
[RTN] rtn/dados >   diretorio existe: /nfs/tmp/bernardozschaber/retinanet-fedbn-dp/input | 12 item(ns): .ready, Dataset, RetinaDataset.py, RetinaExperiment.py, RetinaModel.py, __pycache__, dp.py, federado.py ...
[RTN] rtn/dados >   diretorio existe: /nfs/tmp/bernardozschaber/retinanet-fedbn-dp/input/Dataset | 3 item(ns): Annotation.csv, images, view.py
[RTN] rtn/dados > caminho do dataset encontrado | annotation=/nfs/tmp/bernardozschaber/retinanet-fedbn-dp/input/Dataset/Annotation.csv images=/nfs/tmp/bernardozschaber/retinanet-fedbn-dp/input/Dataset/images
[RTN] OK: localizar o dataset no disco | 0.0s
[RTN] INICIO: indexar as imagens recursivamente
[RTN] rtn/dados > arquivos indexados: 500; nomes repetidos ignorados=0
[RTN] OK: indexar as imagens recursivamente | 0.0s
[RTN] INICIO: ler o Annotation.csv
[RTN] rtn/dados > lendo anotacoes em /nfs/tmp/bernardozschaber/retinanet-fedbn-dp/input/Dataset/Annotation.csv (113694 bytes)
[RTN] rtn/dados > csv interpretado: 3145 linhas; colunas=['filename', 'xmin', 'ymin', 'xmax', 'ymax', 'label']
[RTN] rtn/dados > rotulos presentes: {'bacillus': 2941, 'cluster': 204}; o detector e de uma classe, entao todos contam como objeto positivo
[RTN] rtn/dados > anotacoes validas: 3145 caixas em 200 imagens; duplicatas removidas=0
[RTN] rtn/dados > tamanho das caixas (px originais, sqrt(area)): p10=51.4, mediana=72.3, p90=116.5; largura mediana=71.0, altura mediana=78.0
[RTN] rtn/dados > escala das imagens: 0.5533 (automatica (bacilo mediano -> 40 px)); bacilo mediano passa a ter ~40.0 px
[RTN] OK: ler o Annotation.csv | 0.0s
[RTN] INICIO: validar e carregar as imagens anotadas
[RTN] rtn/dados > imagem excluida por configuracao: S4F18.jpg
[RTN] rtn/dados > conferindo a leitura de 199 imagens anotadas
[RTN] rtn/dados > tamanho original das imagens: largura 794-2560, altura 797-2557
[RTN] rtn/dados > validacao das imagens concluida: legiveis=199, ignoradas=0; cache em RAM=589 MiB (199 imagens)
[RTN] OK: validar e carregar as imagens anotadas | 9.5s
[RTN] INICIO: montar os splits treino/validacao/teste
[RTN] rtn/dados > cruzamento anotacoes x imagens: encontradas=199, ausentes=1
[RTN] rtn/dados > split sem sobreposicao: treino=139, validacao=20, teste=40, semente=42, limite=todas
[RTN] rtn/dados > particoes pytorch criadas: treino=139 imagens (139 recortes/epoca), validacao=20 imagens (108 ladrilhos), teste=40 imagens (208 ladrilhos)
[RTN] OK: montar os splits treino/validacao/teste | 0.2s
[RTN] OK: construcao do Dataset | 9.8s
[RTN] INICIO: montar servidor e clientes
[RTN] rtn/modelo > iniciando a construcao do retinanet R50-FPN v2
[RTN] rtn/modelo > backbone pre-treinado COCO: True
[RTN] INICIO: carregar o detector e o backbone ResNet-50

0.1%
0.2%
0.3%
0.3%
0.4%
0.5%
0.6%
0.7%
0.8%
0.9%
0.9%
1.0%
1.1%
1.2%
1.3%
1.4%
1.5%
1.5%
1.6%
1.7%
1.8%
1.9%
2.0%
2.1%
2.1%
2.2%
2.3%
2.4%
2.5%
2.6%
2.7%
2.7%
2.8%
2.9%
3.0%
3.1%
3.2%
3.3%
3.3%
3.4%
3.5%
3.6%
3.7%
3.8%
3.9%
3.9%
4.0%
4.1%
4.2%
4.3%
4.4%
4.5%
4.5%
4.6%
4.7%
4.8%
4.9%
5.0%
5.1%
5.1%
5.2%
5.3%
5.4%
5.5%
5.6%
5.6%
5.7%
5.8%
5.9%
6.0%
6.1%
6.2%
6.2%
6.3%
6.4%
6.5%
6.6%
6.7%
6.8%
6.8%
6.9%
7.0%
7.1%
7.2%
7.3%
7.4%
7.4%
7.5%
7.6%
7.7%
7.8%
7.9%
8.0%
8.0%
8.1%
8.2%
8.3%
8.4%
8.5%
8.6%
8.6%
8.7%
8.8%
8.9%
9.0%
9.1%
9.2%
9.2%
9.3%
9.4%
9.5%
9.6%
9.7%
9.8%
9.8%
9.9%
10.0%
10.1%
10.2%
10.3%
10.4%
10.4%
10.5%
10.6%
10.7%
10.8%
10.9%
11.0%
11.0%
11.1%
11.2%
11.3%
11.4%
11.5%
11.6%
11.6%
11.7%
11.8%
11.9%
12.0%
12.1%
12.2%
12.2%
12.3%
12.4%
12.5%
12.6%
12.7%
12.8%
12.8%
12.9%
13.0%
13.1%
13.2%
13.3%
13.4%
13.4%
13.5%
13.6%
13.7%
13.8%
13.9%
14.0%
14.0%
14.1%
14.2%
14.3%
14.4%
14.5%
14.6%
14.6%
14.7%
14.8%
14.9%
15.0%
15.1%
15.2%
15.2%
15.3%
15.4%
15.5%
15.6%
15.7%
15.7%
15.8%
15.9%
16.0%
16.1%
16.2%
16.3%
16.3%
16.4%
16.5%
16.6%
16.7%
16.8%
16.9%
16.9%
17.0%
17.1%
17.2%
17.3%
17.4%
17.5%
17.5%
17.6%
17.7%
17.8%
17.9%
18.0%
18.1%
18.1%
18.2%
18.3%
18.4%
18.5%
18.6%
18.7%
18.7%
18.8%
18.9%
19.0%
19.1%
19.2%
19.3%
19.3%
19.4%
19.5%
19.6%
19.7%
19.8%
19.9%
19.9%
20.0%
20.1%
20.2%
20.3%
20.4%
20.5%
20.5%
20.6%
20.7%
20.8%
20.9%
21.0%
21.1%
21.1%
21.2%
21.3%
21.4%
21.5%
21.6%
21.7%
21.7%
21.8%
21.9%
22.0%
22.1%
22.2%
22.3%
22.3%
22.4%
22.5%
22.6%
22.7%
22.8%
22.9%
22.9%
23.0%
23.1%
23.2%
23.3%
23.4%
23.5%
23.5%
23.6%
23.7%
23.8%
23.9%
24.0%
24.1%
24.1%
24.2%
24.3%
24.4%
24.5%
24.6%
24.7%
24.7%
24.8%
24.9%
25.0%
25.1%
25.2%
25.3%
25.3%
25.4%
25.5%
25.6%
25.7%
25.8%
25.8%
25.9%
26.0%
26.1%
26.2%
26.3%
26.4%
26.4%
26.5%
26.6%
26.7%
26.8%
26.9%
27.0%
27.0%
27.1%
27.2%
27.3%
27.4%
27.5%
27.6%
27.6%
27.7%
27.8%
27.9%
28.0%
28.1%
28.2%
28.2%
28.3%
28.4%
28.5%
28.6%
28.7%
28.8%
28.8%
28.9%
29.0%
29.1%
29.2%
29.3%
29.4%
29.4%
29.5%
29.6%
29.7%
29.8%
29.9%
30.0%
30.0%
30.1%
30.2%
30.3%
30.4%
30.5%
30.6%
30.6%
30.7%
30.8%
30.9%
31.0%
31.1%
31.2%
31.2%
31.3%
31.4%
31.5%
31.6%
31.7%
31.8%
31.8%
31.9%
32.0%
32.1%
32.2%
32.3%
32.4%
32.4%
32.5%
32.6%
32.7%
32.8%
32.9%
33.0%
33.0%
33.1%
33.2%
33.3%
33.4%
33.5%
33.6%
33.6%
33.7%
33.8%
33.9%
34.0%
34.1%
34.2%
34.2%
34.3%
34.4%
34.5%
34.6%
34.7%
34.8%
34.8%
34.9%
35.0%
35.1%
35.2%
35.3%
35.4%
35.4%
35.5%
35.6%
35.7%
35.8%
35.9%
35.9%
36.0%
36.1%
36.2%
36.3%
36.4%
36.5%
36.5%
36.6%
36.7%
36.8%
36.9%
37.0%
37.1%
37.1%
37.2%
37.3%
37.4%
37.5%
37.6%
37.7%
37.7%
37.8%
37.9%
38.0%
38.1%
38.2%
38.3%
38.3%
38.4%
38.5%
38.6%
38.7%
38.8%
38.9%
38.9%
39.0%
39.1%
39.2%
39.3%
39.4%
39.5%
39.5%
39.6%
39.7%
39.8%
39.9%
40.0%
40.1%
40.1%
40.2%
40.3%
40.4%
40.5%
40.6%
40.7%
40.7%
40.8%
40.9%
41.0%
41.1%
41.2%
41.3%
41.3%
41.4%
41.5%
41.6%
41.7%
41.8%
41.9%
41.9%
42.0%
42.1%
42.2%
42.3%
42.4%
42.5%
42.5%
42.6%
42.7%
42.8%
42.9%
43.0%
43.1%
43.1%
43.2%
43.3%
43.4%
43.5%
43.6%
43.7%
43.7%
43.8%
43.9%
44.0%
44.1%
44.2%
44.3%
44.3%
44.4%
44.5%
44.6%
44.7%
44.8%
44.9%
44.9%
45.0%
45.1%
45.2%
45.3%
45.4%
45.5%
45.5%
45.6%
45.7%
45.8%
45.9%
46.0%
46.0%
46.1%
46.2%
46.3%
46.4%
46.5%
46.6%
46.6%
46.7%
46.8%
46.9%
47.0%
47.1%
47.2%
47.2%
47.3%
47.4%
47.5%
47.6%
47.7%
47.8%
47.8%
47.9%
48.0%
48.1%
48.2%
48.3%
48.4%
48.4%
48.5%
48.6%
48.7%
48.8%
48.9%
49.0%
49.0%
49.1%
49.2%
49.3%
49.4%
49.5%
49.6%
49.6%
49.7%
49.8%
49.9%
50.0%
50.1%
50.2%
50.2%
50.3%
50.4%
50.5%
50.6%
50.7%
50.8%
50.8%
50.9%
51.0%
51.1%
51.2%
51.3%
51.4%
51.4%
51.5%
51.6%
51.7%
51.8%
51.9%
52.0%
52.0%
52.1%
52.2%
52.3%
52.4%
52.5%
52.6%
52.6%
52.7%
52.8%
52.9%
53.0%
53.1%
53.2%
53.2%
53.3%
53.4%
53.5%
53.6%
53.7%
53.8%
53.8%
53.9%
54.0%
54.1%
54.2%
54.3%
54.4%
54.4%
54.5%
54.6%
54.7%
54.8%
54.9%
55.0%
55.0%
55.1%
55.2%
55.3%
55.4%
55.5%
55.6%
55.6%
55.7%
55.8%
55.9%
56.0%
56.1%
56.2%
56.2%
56.3%
56.4%
56.5%
56.6%
56.7%
56.7%
56.8%
56.9%
57.0%
57.1%
57.2%
57.3%
57.3%
57.4%
57.5%
57.6%
57.7%
57.8%
57.9%
57.9%
58.0%
58.1%
58.2%
58.3%
58.4%
58.5%
58.5%
58.6%
58.7%
58.8%
58.9%
59.0%
59.1%
59.1%
59.2%
59.3%
59.4%
59.5%
59.6%
59.7%
59.7%
59.8%
59.9%
60.0%
60.1%
60.2%
60.3%
60.3%
60.4%
60.5%
60.6%
60.7%
60.8%
60.9%
60.9%
61.0%
61.1%
61.2%
61.3%
61.4%
61.5%
61.5%
61.6%
61.7%
61.8%
61.9%
62.0%
62.1%
62.1%
62.2%
62.3%
62.4%
62.5%
62.6%
62.7%
62.7%
62.8%
62.9%
63.0%
63.1%
63.2%
63.3%
63.3%
63.4%
63.5%
63.6%
63.7%
63.8%
63.9%
63.9%
64.0%
64.1%
64.2%
64.3%
64.4%
64.5%
64.5%
64.6%
64.7%
64.8%
64.9%
65.0%
65.1%
65.1%
65.2%
65.3%
65.4%
65.5%
65.6%
65.7%
65.7%
65.8%
65.9%
66.0%
66.1%
66.2%
66.3%
66.3%
66.4%
66.5%
66.6%
66.7%
66.8%
66.8%
66.9%
67.0%
67.1%
67.2%
67.3%
67.4%
67.4%
67.5%
67.6%
67.7%
67.8%
67.9%
68.0%
68.0%
68.1%
68.2%
68.3%
68.4%
68.5%
68.6%
68.6%
68.7%
68.8%
68.9%
69.0%
69.1%
69.2%
69.2%
69.3%
69.4%
69.5%
69.6%
69.7%
69.8%
69.8%
69.9%
70.0%
70.1%
70.2%
70.3%
70.4%
70.4%
70.5%
70.6%
70.7%
70.8%
70.9%
71.0%
71.0%
71.1%
71.2%
71.3%
71.4%
71.5%
71.6%
71.6%
71.7%
71.8%
71.9%
72.0%
72.1%
72.2%
72.2%
72.3%
72.4%
72.5%
72.6%
72.7%
72.8%
72.8%
72.9%
73.0%
73.1%
73.2%
73.3%
73.4%
73.4%
73.5%
73.6%
73.7%
73.8%
73.9%
74.0%
74.0%
74.1%
74.2%
74.3%
74.4%
74.5%
74.6%
74.6%
74.7%
74.8%
74.9%
75.0%
75.1%
75.2%
75.2%
75.3%
75.4%
75.5%
75.6%
75.7%
75.8%
75.8%
75.9%
76.0%
76.1%
76.2%
76.3%
76.4%
76.4%
76.5%
76.6%
76.7%
76.8%
76.9%
76.9%
77.0%
77.1%
77.2%
77.3%
77.4%
77.5%
77.5%
77.6%
77.7%
77.8%
77.9%
78.0%
78.1%
78.1%
78.2%
78.3%
78.4%
78.5%
78.6%
78.7%
78.7%
78.8%
78.9%
79.0%
79.1%
79.2%
79.3%
79.3%
79.4%
79.5%
79.6%
79.7%
79.8%
79.9%
79.9%
80.0%
80.1%
80.2%
80.3%
80.4%
80.5%
80.5%
80.6%
80.7%
80.8%
80.9%
81.0%
81.1%
81.1%
81.2%
81.3%
81.4%
81.5%
81.6%
81.7%
81.7%
81.8%
81.9%
82.0%
82.1%
82.2%
82.3%
82.3%
82.4%
82.5%
82.6%
82.7%
82.8%
82.9%
82.9%
83.0%
83.1%
83.2%
83.3%
83.4%
83.5%
83.5%
83.6%
83.7%
83.8%
83.9%
84.0%
84.1%
84.1%
84.2%
84.3%
84.4%
84.5%
84.6%
84.7%
84.7%
84.8%
84.9%
85.0%
85.1%
85.2%
85.3%
85.3%
85.4%
85.5%
85.6%
85.7%
85.8%
85.9%
85.9%
86.0%
86.1%
86.2%
86.3%
86.4%
86.5%
86.5%
86.6%
86.7%
86.8%
86.9%
87.0%
87.0%
87.1%
87.2%
87.3%
87.4%
87.5%
87.6%
87.6%
87.7%
87.8%
87.9%
88.0%
88.1%
88.2%
88.2%
88.3%
88.4%
88.5%
88.6%
88.7%
88.8%
88.8%
88.9%
89.0%
89.1%
89.2%
89.3%
89.4%
89.4%
89.5%
89.6%
89.7%
89.8%
89.9%
90.0%
90.0%
90.1%
90.2%
90.3%
90.4%
90.5%
90.6%
90.6%
90.7%
90.8%
90.9%
91.0%
91.1%
91.2%
91.2%
91.3%
91.4%
91.5%
91.6%
91.7%
91.8%
91.8%
91.9%
92.0%
92.1%
92.2%
92.3%
92.4%
92.4%
92.5%
92.6%
92.7%
92.8%
92.9%
93.0%
93.0%
93.1%
93.2%
93.3%
93.4%
93.5%
93.6%
93.6%
93.7%
93.8%
93.9%
94.0%
94.1%
94.2%
94.2%
94.3%
94.4%
94.5%
94.6%
94.7%
94.8%
94.8%
94.9%
95.0%
95.1%
95.2%
95.3%
95.4%
95.4%
95.5%
95.6%
95.7%
95.8%
95.9%
96.0%
96.0%
96.1%
96.2%
96.3%
96.4%
96.5%
96.6%
96.6%
96.7%
96.8%
96.9%
97.0%
97.1%
97.1%
97.2%
97.3%
97.4%
97.5%
97.6%
97.7%
97.7%
97.8%
97.9%
98.0%
98.1%
98.2%
98.3%
98.3%
98.4%
98.5%
98.6%
98.7%
98.8%
98.9%
98.9%
99.0%
99.1%
99.2%
99.3%
99.4%
99.5%
99.5%
99.6%
99.7%
99.8%
99.9%
100.0%
100.0%
Downloading: "https://download.pytorch.org/models/retinanet_resnet50_fpn_v2_coco-5905b1c5.pth" to /root/.cache/torch/hub/checkpoints/retinanet_resnet50_fpn_v2_coco-5905b1c5.pth
[RTN] OK: carregar o detector e o backbone ResNet-50 | 7.3s
[RTN] INICIO: ajustar ancoras e cabeca de classificacao
[RTN] OK: ajustar ancoras e cabeca de classificacao | 0.0s
[RTN] rtn/modelo > ancoras: ((16, 20, 25), (32, 40, 51), (64, 81, 102), (128, 161, 203), (256, 323, 406)); classes=2 (inclui o fundo); camadas treinaveis do backbone=5
[RTN] rtn/modelo > entrada fixa em 640x640; score_thresh=0.05, nms_thresh=0.3, detections_per_img=300
[RTN] rtn/modelo > parametros: total=36,352,630, treinaveis=36,352,630
[RTN] rtn/modelo > construcao concluida
[RTN] rtn/exp > experimento centralizado criado
[RTN] rtn/exp > dispositivo selecionado: cuda
[RTN] rtn/exp > gpu: NVIDIA H200 MIG 1g.18gb; CUDA=12.6
[RTN] rtn/exp > treinamento: epochs=240, lr=0.0019415041246955004, momentum=0.9481744067950815, weight_decay=0.0003462732784236152, warmup=300 passos + cosseno, grad_clip=5.0
[RTN] rtn/exp > avaliacao (protocolo da tese): IoU=0.1, limiar de score=0.5, NMS entre ladrilhos=0.25
[RTN] rtn/exp > checkpoint: /output/retinanet_bacilos.pt
[RTN] fl/dp > modelo: 53 BatchNorm -> FrozenBatchNorm2d; escopo treinavel=cabecas (28 tensores, 4,847,158 parametros)
[RTN] fl/srv > estrategia=fedbn; modelo: 36,299,510 parametros, state_dict=145.6 MB; trafega por envio=19.4 MB (12/309 tensores; GroupNorm treinaveis: 16 tensores, locais)
[RTN] fl/dados > cliente 0: laminas=['S4'], treino=21, validacao=1, teste=2 imagens
[RTN] fl/dados > cliente 1: laminas=['S5'], treino=19, validacao=2, teste=4 imagens
[RTN] fl/dados > cliente 2: laminas=['S3', 'S7'], treino=35, validacao=8, teste=7 imagens
[RTN] fl/dados > cliente 3: laminas=['S1', 'S6'], treino=33, validacao=5, teste=12 imagens
[RTN] fl/dados > cliente 4: laminas=['S2', 'S8'], treino=31, validacao=4, teste=15 imagens
[RTN] fl/dp > cliente 0: 21 amostras, taxa de amostragem=0.190, 1440 passos, sigma=3.840, corte C=1.0, alvo epsilon=8.0 (delta=0.001)
[RTN] fl/dp > cliente 1: 19 amostras, taxa de amostragem=0.211, 1200 passos, sigma=3.872, corte C=1.0, alvo epsilon=8.0 (delta=0.001)
[RTN] fl/dp > cliente 2: 35 amostras, taxa de amostragem=0.114, 2160 passos, sigma=2.864, corte C=1.0, alvo epsilon=8.0 (delta=0.001)
[RTN] fl/dp > cliente 3: 33 amostras, taxa de amostragem=0.121, 2160 passos, sigma=3.027, corte C=1.0, alvo epsilon=8.0 (delta=0.001)
[RTN] fl/dp > cliente 4: 31 amostras, taxa de amostragem=0.129, 1920 passos, sigma=3.037, corte C=1.0, alvo epsilon=8.0 (delta=0.001)
[RTN] tracker > energia da GPU: fonte=nvml-contador
[codecarbon INFO @ 07:51:28] offline tracker init
[codecarbon WARNING @ 07:51:28] Multiple instances of codecarbon are allowed to run at the same time.
/nfs/tmp/bernardozschaber/retinanet-fedbn-dp/input/tracker.py:266: FutureWarning: The save_to_* parameters are deprecated and will be removed in a future version. Use output_methods=[OutputMethod.CSV, ...] instead.
  self.tracker = OfflineEmissionsTracker(
[RTN] tracker > CodeCarbon ligado (energia total de CPU + GPU + RAM do run)
[RTN] tracker > saidas em /output/tracker
[RTN] OK: montar servidor e clientes | 12.5s
[RTN] INICIO: treino federado (fedbn)
[RTN] fl/srv > INICIO: fedbn, 5 clientes (lamina), 30 rodadas x 8 epoca(s) local(is)
[RTN] fl/srv > ===== rodada 1/30 =====
[RTN] rtn/treino > inicio da epoca 1/240; lotes=6
