━━━ Pod: kvol-tbdatasettestandoupload-main-0 ━━━
[volcanopy] /output   -> /nfs/tmp/bernardozschaber/tbdatasettestandoupload/output
[volcanopy] /workspace -> /nfs/tmp/bernardozschaber/tbdatasettestandoupload/input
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
   ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 2.0/2.0 MB 25.0 MB/s eta 0:00:00
Downloading setuptools-84.2.1-py3-none-any.whl (876 kB)
   ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 876.3/876.3 kB 43.8 MB/s eta 0:00:00
Downloading wheel-0.48.0-py3-none-any.whl (33 kB)
Downloading packaging-26.4-py3-none-any.whl (140 kB)
   ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 140.0/140.0 kB 57.3 MB/s eta 0:00:00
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
Collecting torch (from -r requirements.txt (line 1))
  Downloading torch-2.15.0-cp311-cp311-manylinux_2_28_x86_64.whl.metadata (36 kB)
Collecting torchvision (from -r requirements.txt (line 2))
  Downloading torchvision-0.29.2-py3-none-manylinux_2_28_x86_64.whl.metadata (5.7 kB)
Collecting numpy (from -r requirements.txt (line 3))
  Downloading numpy-2.4.6-cp311-cp311-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl.metadata (6.6 kB)
Collecting pandas (from -r requirements.txt (line 4))
  Downloading pandas-3.1.2-cp311-cp311-manylinux_2_24_x86_64.manylinux_2_28_x86_64.whl.metadata (16 kB)
Collecting opencv-python-headless (from -r requirements.txt (line 5))
  Downloading opencv_python_headless-5.1.0.95-cp37-abi3-manylinux_2_28_x86_64.whl.metadata (20 kB)
Collecting optuna<5,>=4.0 (from -r requirements.txt (line 6))
  Downloading optuna-4.9.0-py3-none-any.whl.metadata (15 kB)
Collecting scikit-learn (from -r requirements.txt (line 7))
  Downloading scikit_learn-1.9.1-cp311-cp311-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl.metadata (9.3 kB)
Collecting alembic>=1.5.0 (from optuna<5,>=4.0->-r requirements.txt (line 6))
  Downloading alembic-1.20.1-py3-none-any.whl.metadata (7.3 kB)
Collecting colorlog (from optuna<5,>=4.0->-r requirements.txt (line 6))
  Downloading colorlog-6.12.0-py3-none-any.whl.metadata (11 kB)
Requirement already satisfied: packaging>=20.0 in /tmp/venv/lib/python3.11/site-packages (from optuna<5,>=4.0->-r requirements.txt (line 6)) (26.4)
Collecting sqlalchemy>=1.4.2 (from optuna<5,>=4.0->-r requirements.txt (line 6))
  Downloading sqlalchemy-2.1.9-cp311-cp311-manylinux2014_x86_64.manylinux_2_17_x86_64.manylinux_2_28_x86_64.whl.metadata (9.7 kB)
Collecting tqdm (from optuna<5,>=4.0->-r requirements.txt (line 6))
  Downloading tqdm-4.70.1-py3-none-any.whl.metadata (57 kB)
Collecting PyYAML (from optuna<5,>=4.0->-r requirements.txt (line 6))
  Downloading pyyaml-6.0.4-cp311-cp311-manylinux2014_x86_64.manylinux_2_17_x86_64.manylinux_2_28_x86_64.whl.metadata (2.3 kB)
Collecting filelock (from torch->-r requirements.txt (line 1))
  Downloading filelock-4.3.2-py3-none-any.whl.metadata (2.3 kB)
Collecting typing-extensions>=4.13.0 (from torch->-r requirements.txt (line 1))
  Downloading typing_extensions-4.16.0-py3-none-any.whl.metadata (3.3 kB)
Requirement already satisfied: setuptools>=77.0.3 in /tmp/venv/lib/python3.11/site-packages (from torch->-r requirements.txt (line 1)) (84.2.1)
Collecting sympy>=1.13.3 (from torch->-r requirements.txt (line 1))
  Downloading sympy-1.14.0-py3-none-any.whl.metadata (12 kB)
Collecting networkx>=2.5.1 (from torch->-r requirements.txt (line 1))
  Downloading networkx-3.6.1-py3-none-any.whl.metadata (6.8 kB)
Collecting jinja2 (from torch->-r requirements.txt (line 1))
  Downloading jinja2-3.1.6-py3-none-any.whl.metadata (2.9 kB)
Collecting fsspec>=0.8.5 (from torch->-r requirements.txt (line 1))
  Downloading fsspec-2026.9.0-py3-none-any.whl.metadata (10 kB)
Collecting cuda-toolkit==13.2.2 (from cuda-toolkit[cublas,cudart,cufft,cufile,cupti,cusolver,cusparse,nvjitlink,nvrtc,nvtx]==13.2.2; platform_system == "Linux"->torch->-r requirements.txt (line 1))
  Downloading cuda_toolkit-13.2.2-py2.py3-none-any.whl.metadata (20 kB)
Collecting cuda-bindings<14,>=13.0.3 (from torch->-r requirements.txt (line 1))
  Downloading cuda_bindings-13.5.0-cp311-cp311-manylinux_2_24_x86_64.manylinux_2_28_x86_64.whl.metadata (2.5 kB)
Collecting nvidia-cudnn-cu13==9.26.0.51 (from torch->-r requirements.txt (line 1))
  Downloading nvidia_cudnn_cu13-9.26.0.51-py3-none-manylinux_2_27_x86_64.whl.metadata (1.9 kB)
Collecting nvidia-cusparselt-cu13==0.8.1 (from torch->-r requirements.txt (line 1))
  Downloading nvidia_cusparselt_cu13-0.8.1-py3-none-manylinux2014_x86_64.whl.metadata (12 kB)
Collecting nvidia-nccl-cu13==2.30.7 (from torch->-r requirements.txt (line 1))
  Downloading nvidia_nccl_cu13-2.30.7-py3-none-manylinux_2_18_x86_64.whl.metadata (2.1 kB)
Collecting nvidia-nvshmem-cu13==3.7.2 (from torch->-r requirements.txt (line 1))
  Downloading nvidia_nvshmem_cu13-3.7.2-py3-none-manylinux2014_x86_64.manylinux_2_17_x86_64.whl.metadata (2.2 kB)
Collecting triton~=3.9.0 (from torch->-r requirements.txt (line 1))
  Downloading triton-3.9.0-cp311-cp311-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl.metadata (978 bytes)
Collecting nvidia-cublas==13.4.1.3.* (from cuda-toolkit[cublas,cudart,cufft,cufile,cupti,cusolver,cusparse,nvjitlink,nvrtc,nvtx]==13.2.2; platform_system == "Linux"->torch->-r requirements.txt (line 1))
  Downloading nvidia_cublas-13.4.1.3-py3-none-manylinux_2_27_x86_64.whl.metadata (1.8 kB)
Collecting nvidia-cuda-nvrtc==13.2.86.* (from cuda-toolkit[cublas,cudart,cufft,cufile,cupti,cusolver,cusparse,nvjitlink,nvrtc,nvtx]==13.2.2; platform_system == "Linux"->torch->-r requirements.txt (line 1))
  Downloading nvidia_cuda_nvrtc-13.2.86-py3-none-manylinux2010_x86_64.manylinux_2_12_x86_64.whl.metadata (1.8 kB)
Collecting nvidia-cuda-runtime==13.2.86.* (from cuda-toolkit[cublas,cudart,cufft,cufile,cupti,cusolver,cusparse,nvjitlink,nvrtc,nvtx]==13.2.2; platform_system == "Linux"->torch->-r requirements.txt (line 1))
  Downloading nvidia_cuda_runtime-13.2.86-py3-none-manylinux2014_x86_64.manylinux_2_17_x86_64.whl.metadata (1.8 kB)
Collecting nvidia-cufft==12.2.0.57.* (from cuda-toolkit[cublas,cudart,cufft,cufile,cupti,cusolver,cusparse,nvjitlink,nvrtc,nvtx]==13.2.2; platform_system == "Linux"->torch->-r requirements.txt (line 1))
  Downloading nvidia_cufft-12.2.0.57-py3-none-manylinux2014_x86_64.manylinux_2_17_x86_64.whl.metadata (1.8 kB)
Collecting nvidia-nvjitlink<14,>=13.2.86 (from cuda-toolkit[cublas,cudart,cufft,cufile,cupti,cusolver,cusparse,nvjitlink,nvrtc,nvtx]==13.2.2; platform_system == "Linux"->torch->-r requirements.txt (line 1))
  Downloading nvidia_nvjitlink-13.5.37-py3-none-manylinux2010_x86_64.manylinux_2_12_x86_64.whl.metadata (1.8 kB)
Collecting nvidia-cufile==1.17.1.22.* (from cuda-toolkit[cublas,cudart,cufft,cufile,cupti,cusolver,cusparse,nvjitlink,nvrtc,nvtx]==13.2.2; platform_system == "Linux"->torch->-r requirements.txt (line 1))
  Downloading nvidia_cufile-1.17.1.22-py3-none-manylinux_2_27_x86_64.whl.metadata (1.8 kB)
Collecting nvidia-cuda-cupti==13.2.86.* (from cuda-toolkit[cublas,cudart,cufft,cufile,cupti,cusolver,cusparse,nvjitlink,nvrtc,nvtx]==13.2.2; platform_system == "Linux"->torch->-r requirements.txt (line 1))
  Downloading nvidia_cuda_cupti-13.2.86-py3-none-manylinux_2_25_x86_64.whl.metadata (1.8 kB)
Collecting nvidia-cusolver==12.2.0.11.* (from cuda-toolkit[cublas,cudart,cufft,cufile,cupti,cusolver,cusparse,nvjitlink,nvrtc,nvtx]==13.2.2; platform_system == "Linux"->torch->-r requirements.txt (line 1))
  Downloading nvidia_cusolver-12.2.0.11-py3-none-manylinux_2_27_x86_64.whl.metadata (1.9 kB)
Collecting nvidia-cusparse==12.7.10.12.* (from cuda-toolkit[cublas,cudart,cufft,cufile,cupti,cusolver,cusparse,nvjitlink,nvrtc,nvtx]==13.2.2; platform_system == "Linux"->torch->-r requirements.txt (line 1))
  Downloading nvidia_cusparse-12.7.10.12-py3-none-manylinux2014_x86_64.manylinux_2_17_x86_64.whl.metadata (1.8 kB)
Collecting nvidia-nvtx==13.2.86.* (from cuda-toolkit[cublas,cudart,cufft,cufile,cupti,cusolver,cusparse,nvjitlink,nvrtc,nvtx]==13.2.2; platform_system == "Linux"->torch->-r requirements.txt (line 1))
  Downloading nvidia_nvtx-13.2.86-py3-none-manylinux1_x86_64.manylinux_2_5_x86_64.whl.metadata (1.9 kB)
Collecting nvidia-cuda-cccl (from nvidia-nvshmem-cu13==3.7.2->torch->-r requirements.txt (line 1))
  Downloading nvidia_cuda_cccl-13.3.5.0.6-py3-none-manylinux2014_x86_64.manylinux_2_17_x86_64.whl.metadata (1.7 kB)
Collecting cuda-pathfinder>=1.4.2 (from cuda-bindings<14,>=13.0.3->torch->-r requirements.txt (line 1))
  Downloading cuda_pathfinder-1.9.1-py3-none-any.whl.metadata (1.9 kB)
Collecting pillow!=8.3.*,>=5.3.0 (from torchvision->-r requirements.txt (line 2))
  Downloading pillow-13.0.0-cp311-cp311-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl.metadata (9.1 kB)
Collecting python-dateutil>=2.9.0 (from pandas->-r requirements.txt (line 4))
  Downloading python_dateutil-4.0.0-py3-none-any.whl.metadata (7.3 kB)
Collecting scipy>=1.10.0 (from scikit-learn->-r requirements.txt (line 7))
  Downloading scipy-1.17.1-cp311-cp311-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl.metadata (62 kB)
Collecting joblib>=1.4.0 (from scikit-learn->-r requirements.txt (line 7))
  Downloading joblib-1.6.0-py3-none-any.whl.metadata (6.5 kB)
Collecting narwhals>=2.0.1 (from scikit-learn->-r requirements.txt (line 7))
  Downloading narwhals-2.30.0-py3-none-any.whl.metadata (15 kB)
Collecting threadpoolctl>=3.5.0 (from scikit-learn->-r requirements.txt (line 7))
  Downloading threadpoolctl-3.8.0-py3-none-any.whl.metadata (29 kB)
Collecting Mako (from alembic>=1.5.0->optuna<5,>=4.0->-r requirements.txt (line 6))
  Downloading mako-1.4.3-py3-none-any.whl.metadata (2.9 kB)
Collecting cloudpickle>=3.0 (from joblib>=1.4.0->scikit-learn->-r requirements.txt (line 7))
  Downloading cloudpickle-3.1.3-py3-none-any.whl.metadata (7.1 kB)
Collecting tzdata (from python-dateutil>=2.9.0->pandas->-r requirements.txt (line 4))
  Downloading tzdata-2026.6-py2.py3-none-any.whl.metadata (1.4 kB)
Collecting mpmath<1.4,>=1.1.0 (from sympy>=1.13.3->torch->-r requirements.txt (line 1))
  Downloading mpmath-1.3.0-py3-none-any.whl.metadata (8.6 kB)
Collecting MarkupSafe>=2.0 (from jinja2->torch->-r requirements.txt (line 1))
  Downloading markupsafe-3.0.4-cp311-cp311-manylinux2014_x86_64.manylinux_2_17_x86_64.manylinux_2_28_x86_64.whl.metadata (2.7 kB)
Downloading optuna-4.9.0-py3-none-any.whl (425 kB)
Downloading torch-2.15.0-cp311-cp311-manylinux_2_28_x86_64.whl (539.1 MB)
   ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 539.1/539.1 MB 29.8 MB/s  0:00:15
Downloading cuda_toolkit-13.2.2-py2.py3-none-any.whl (2.6 kB)
Downloading nvidia_cudnn_cu13-9.26.0.51-py3-none-manylinux_2_27_x86_64.whl (519.2 MB)
   ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 519.2/519.2 MB 29.1 MB/s  0:00:16
Downloading nvidia_cusparselt_cu13-0.8.1-py3-none-manylinux2014_x86_64.whl (170.1 MB)
   ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 170.1/170.1 MB 31.2 MB/s  0:00:05
Downloading nvidia_nccl_cu13-2.30.7-py3-none-manylinux_2_18_x86_64.whl (216.0 MB)
   ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 216.0/216.0 MB 44.6 MB/s  0:00:04
Downloading nvidia_nvshmem_cu13-3.7.2-py3-none-manylinux2014_x86_64.manylinux_2_17_x86_64.whl (135.4 MB)
   ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 135.4/135.4 MB 50.3 MB/s  0:00:02
Downloading cuda_bindings-13.5.0-cp311-cp311-manylinux_2_24_x86_64.manylinux_2_28_x86_64.whl (8.4 MB)
   ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 8.4/8.4 MB 53.2 MB/s  0:00:00
Downloading nvidia_cublas-13.4.1.3-py3-none-manylinux_2_27_x86_64.whl (404.9 MB)
   ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 404.9/404.9 MB 33.2 MB/s  0:00:10
Downloading nvidia_cuda_cupti-13.2.86-py3-none-manylinux_2_25_x86_64.whl (12.0 MB)
   ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 12.0/12.0 MB 30.8 MB/s  0:00:00
Downloading nvidia_cuda_nvrtc-13.2.86-py3-none-manylinux2010_x86_64.manylinux_2_12_x86_64.whl (47.0 MB)
   ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 47.0/47.0 MB 31.6 MB/s  0:00:01
Downloading nvidia_cuda_runtime-13.2.86-py3-none-manylinux2014_x86_64.manylinux_2_17_x86_64.whl (2.3 MB)
   ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 2.3/2.3 MB 32.1 MB/s  0:00:00
Downloading nvidia_cufft-12.2.0.57-py3-none-manylinux2014_x86_64.manylinux_2_17_x86_64.whl (218.3 MB)
   ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 218.3/218.3 MB 30.5 MB/s  0:00:07
Downloading nvidia_cufile-1.17.1.22-py3-none-manylinux_2_27_x86_64.whl (1.4 MB)
   ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 1.4/1.4 MB 27.5 MB/s  0:00:00
Downloading nvidia_cusolver-12.2.0.11-py3-none-manylinux_2_27_x86_64.whl (227.9 MB)
   ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 227.9/227.9 MB 32.0 MB/s  0:00:07
Downloading nvidia_cusparse-12.7.10.12-py3-none-manylinux2014_x86_64.manylinux_2_17_x86_64.whl (151.0 MB)
   ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 151.0/151.0 MB 30.3 MB/s  0:00:04
Downloading nvidia_nvjitlink-13.5.37-py3-none-manylinux2010_x86_64.manylinux_2_12_x86_64.whl (46.6 MB)
   ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 46.6/46.6 MB 36.2 MB/s  0:00:01
Downloading nvidia_nvtx-13.2.86-py3-none-manylinux1_x86_64.manylinux_2_5_x86_64.whl (153 kB)
Downloading triton-3.9.0-cp311-cp311-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl (285.8 MB)
   ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 285.8/285.8 MB 29.2 MB/s  0:00:09
Downloading torchvision-0.29.2-py3-none-manylinux_2_28_x86_64.whl (7.6 MB)
   ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 7.6/7.6 MB 27.8 MB/s  0:00:00
Downloading numpy-2.4.6-cp311-cp311-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl (16.9 MB)
   ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 16.9/16.9 MB 35.9 MB/s  0:00:00
Downloading pandas-3.1.2-cp311-cp311-manylinux_2_24_x86_64.manylinux_2_28_x86_64.whl (12.4 MB)
   ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 12.4/12.4 MB 33.7 MB/s  0:00:00
Downloading opencv_python_headless-5.1.0.95-cp37-abi3-manylinux_2_28_x86_64.whl (63.7 MB)
   ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 63.7/63.7 MB 32.8 MB/s  0:00:01
Downloading scikit_learn-1.9.1-cp311-cp311-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl (9.3 MB)
   ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 9.3/9.3 MB 34.0 MB/s  0:00:00
Downloading alembic-1.20.1-py3-none-any.whl (270 kB)
Downloading cuda_pathfinder-1.9.1-py3-none-any.whl (63 kB)
Downloading fsspec-2026.9.0-py3-none-any.whl (221 kB)
Downloading joblib-1.6.0-py3-none-any.whl (306 kB)
Downloading cloudpickle-3.1.3-py3-none-any.whl (22 kB)
Downloading narwhals-2.30.0-py3-none-any.whl (510 kB)
Downloading networkx-3.6.1-py3-none-any.whl (2.1 MB)
   ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 2.1/2.1 MB 34.5 MB/s  0:00:00
Downloading pillow-13.0.0-cp311-cp311-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl (7.1 MB)
   ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 7.1/7.1 MB 34.3 MB/s  0:00:00
Downloading python_dateutil-4.0.0-py3-none-any.whl (92 kB)
Downloading scipy-1.17.1-cp311-cp311-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl (35.3 MB)
   ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 35.3/35.3 MB 33.4 MB/s  0:00:01
Downloading sqlalchemy-2.1.9-cp311-cp311-manylinux2014_x86_64.manylinux_2_17_x86_64.manylinux_2_28_x86_64.whl (4.7 MB)
   ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 4.7/4.7 MB 31.3 MB/s  0:00:00
Downloading sympy-1.14.0-py3-none-any.whl (6.3 MB)
   ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 6.3/6.3 MB 34.8 MB/s  0:00:00
Downloading mpmath-1.3.0-py3-none-any.whl (536 kB)
   ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 536.2/536.2 kB 23.7 MB/s  0:00:00
Downloading threadpoolctl-3.8.0-py3-none-any.whl (32 kB)
Downloading typing_extensions-4.16.0-py3-none-any.whl (45 kB)
Downloading colorlog-6.12.0-py3-none-any.whl (12 kB)
Downloading filelock-4.3.2-py3-none-any.whl (244 kB)
Downloading jinja2-3.1.6-py3-none-any.whl (134 kB)
Downloading markupsafe-3.0.4-cp311-cp311-manylinux2014_x86_64.manylinux_2_17_x86_64.manylinux_2_28_x86_64.whl (22 kB)
Downloading mako-1.4.3-py3-none-any.whl (80 kB)
Downloading nvidia_cuda_cccl-13.3.5.0.6-py3-none-manylinux2014_x86_64.manylinux_2_17_x86_64.whl (4.1 MB)
   ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 4.1/4.1 MB 36.1 MB/s  0:00:00
Downloading pyyaml-6.0.4-cp311-cp311-manylinux2014_x86_64.manylinux_2_17_x86_64.manylinux_2_28_x86_64.whl (828 kB)
   ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 828.0/828.0 kB 25.0 MB/s  0:00:00
Downloading tqdm-4.70.1-py3-none-any.whl (80 kB)
Downloading tzdata-2026.6-py2.py3-none-any.whl (348 kB)
Installing collected packages: nvidia-cusparselt-cu13, mpmath, cuda-toolkit, tzdata, typing-extensions, triton, tqdm, threadpoolctl, sympy, PyYAML, pillow, nvidia-nvtx, nvidia-nvjitlink, nvidia-nccl-cu13, nvidia-cufile, nvidia-cuda-runtime, nvidia-cuda-nvrtc, nvidia-cuda-cupti, nvidia-cuda-cccl, numpy, networkx, narwhals, MarkupSafe, fsspec, filelock, cuda-pathfinder, colorlog, cloudpickle, sqlalchemy, scipy, python-dateutil, opencv-python-headless, nvidia-nvshmem-cu13, nvidia-cusparse, nvidia-cufft, nvidia-cublas, Mako, joblib, jinja2, cuda-bindings, scikit-learn, pandas, nvidia-cusolver, nvidia-cudnn-cu13, alembic, optuna, torch, torchvision

Successfully installed Mako-1.4.3 MarkupSafe-3.0.4 PyYAML-6.0.4 alembic-1.20.1 cloudpickle-3.1.3 colorlog-6.12.0 cuda-bindings-13.5.0 cuda-pathfinder-1.9.1 cuda-toolkit-13.2.2 filelock-4.3.2 fsspec-2026.9.0 jinja2-3.1.6 joblib-1.6.0 mpmath-1.3.0 narwhals-2.30.0 networkx-3.6.1 numpy-2.4.6 nvidia-cublas-13.4.1.3 nvidia-cuda-cccl-13.3.5.0.6 nvidia-cuda-cupti-13.2.86 nvidia-cuda-nvrtc-13.2.86 nvidia-cuda-runtime-13.2.86 nvidia-cudnn-cu13-9.26.0.51 nvidia-cufft-12.2.0.57 nvidia-cufile-1.17.1.22 nvidia-cusolver-12.2.0.11 nvidia-cusparse-12.7.10.12 nvidia-cusparselt-cu13-0.8.1 nvidia-nccl-cu13-2.30.7 nvidia-nvjitlink-13.5.37 nvidia-nvshmem-cu13-3.7.2 nvidia-nvtx-13.2.86 opencv-python-headless-5.1.0.95 optuna-4.9.0 pandas-3.1.2 pillow-13.0.0 python-dateutil-4.0.0 scikit-learn-1.9.1 scipy-1.17.1 sqlalchemy-2.1.9 sympy-1.14.0 threadpoolctl-3.8.0 torch-2.15.0 torchvision-0.29.2 tqdm-4.70.1 triton-3.9.0 typing-extensions-4.16.0 tzdata-2026.6
[volcanopy] Running main.py...
[volcanopy] stdout/stderr também sendo gravado em /output/output.txt
[RTN] rtn/run > experimento de hiperparametros: retinanet-optunaFocalF1-flautim2
/tmp/venv/lib/python3.11/site-packages/torch/cuda/__init__.py:241: UserWarning: CUDA initialization: The NVIDIA driver on your system is too old (found version 12080). Please update your GPU driver by downloading and installing a new version from the URL: http://www.nvidia.com/Download/index.aspx Alternatively, go to: https://pytorch.org to install a PyTorch version that has been compiled with your version of the CUDA driver. (Triggered internally at /__w/pytorch/pytorch/c10/cuda/CUDAFunctions.cpp:119.)
  return torch._C._cuda_getDeviceCount() > 0
[RTN] rtn/run > ambiente | python=3.11.18 torch=2.15.0+cu132 cuda=False cwd=/nfs/tmp/bernardozschaber/tbdatasettestandoupload/input codigo=/nfs/tmp/bernardozschaber/tbdatasettestandoupload/input output=/output
[RTN] rtn/run > AVISO: torch nao enxerga GPU; o treino vai rodar na CPU (torch 2.15.0+cu132, CUDA do torch=13.2). Se o job pediu GPU, confira a compatibilidade do driver
[RTN] rtn/run > arquivos na pasta do codigo: ['.DS_Store', '.ready', 'Dataset', 'RetinaDataset.py', 'RetinaExperiment.py', 'RetinaModel.py', '__pycache__', 'fl_common.py', 'main.py', 'requirements.txt']
[RTN] rtn/run > variaveis RETINA_*: {'RETINA_EPOCHS': '2', 'RETINA_OPTUNA_TRIALS': '2', 'RETINA_TRIAL_EPOCHS': '2', 'RETINA_TRIAL_VAL_EVERY': '1'}
[RTN] INICIO: importar o optuna
[RTN] rtn/optuna > versao 4.9.0
[RTN] OK: importar o optuna | 0.0s
[RTN] rtn/run > pasta do dataset: /nfs/tmp/bernardozschaber/tbdatasettestandoupload/input/Dataset | conteudo=['Annotation.csv', 'images', 'view.py']; imagens .jpg em images/=500
[RTN] INICIO: construcao do Dataset
[RTN] rtn/dados > inicializando o dataset de bacilos
[RTN] rtn/dados > configuracao: tile_size=640, tile_overlap=128, crops_por_imagem=8, batch_size=4, num_workers=0, shuffle=True, semente=42, max_images=todas
[RTN] INICIO: localizar o dataset no disco
[RTN] rtn/dados > procurando o dataset a partir de: /nfs/tmp/bernardozschaber/tbdatasettestandoupload/input/Dataset
[RTN] rtn/dados >   diretorio existe: /nfs | 2 item(ns): .migracao, tmp
[RTN] rtn/dados >   diretorio existe: /nfs/tmp | 38 item(ns): abraao-couto, allana-tavares, ana-teste, arthur-faria, beatriz@fl, bernardoloeseramaral, bernardozschaber, beto-teste ...
[RTN] rtn/dados >   diretorio existe: /nfs/tmp/bernardozschaber | 37 item(ns): .keep, 1111111, 1again, 22222222, 2again, 333333333, 3again, 4444444 ...
[RTN] rtn/dados >   diretorio existe: /nfs/tmp/bernardozschaber/tbdatasettestandoupload | 2 item(ns): input, output
[RTN] rtn/dados >   diretorio existe: /nfs/tmp/bernardozschaber/tbdatasettestandoupload/input | 10 item(ns): .DS_Store, .ready, Dataset, RetinaDataset.py, RetinaExperiment.py, RetinaModel.py, __pycache__, fl_common.py ...
[RTN] rtn/dados >   diretorio existe: /nfs/tmp/bernardozschaber/tbdatasettestandoupload/input/Dataset | 3 item(ns): Annotation.csv, images, view.py
[RTN] rtn/dados > caminho do dataset encontrado | annotation=/nfs/tmp/bernardozschaber/tbdatasettestandoupload/input/Dataset/Annotation.csv images=/nfs/tmp/bernardozschaber/tbdatasettestandoupload/input/Dataset/images
[RTN] OK: localizar o dataset no disco | 0.0s
[RTN] INICIO: indexar as imagens recursivamente
[RTN] rtn/dados > arquivos indexados: 500; nomes repetidos ignorados=0
[RTN] OK: indexar as imagens recursivamente | 0.0s
[RTN] INICIO: ler o Annotation.csv
[RTN] rtn/dados > lendo anotacoes em /nfs/tmp/bernardozschaber/tbdatasettestandoupload/input/Dataset/Annotation.csv (113694 bytes)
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
[RTN] OK: validar e carregar as imagens anotadas | 7.0s
[RTN] INICIO: montar os splits treino/validacao/teste
[RTN] rtn/dados > cruzamento anotacoes x imagens: encontradas=199, ausentes=1
[RTN] rtn/dados > split sem sobreposicao: treino=139, validacao=20, teste=40, semente=42, limite=todas
[RTN] rtn/dados > particoes pytorch criadas: treino=139 imagens (1112 recortes/epoca), validacao=20 imagens (108 ladrilhos), teste=40 imagens (208 ladrilhos)
[RTN] OK: montar os splits treino/validacao/teste | 0.1s
[RTN] OK: construcao do Dataset | 7.1s
[RTN] rtn/optuna > busca: 2 trials x 2 epocas (validacao a cada 1), timeout=10.0h, objetivo=F1 na validacao, resultados em /output/optuna
/tmp/venv/lib/python3.11/site-packages/optuna/_experimental.py:33: ExperimentalWarning: Argument ``multivariate`` is an experimental feature. The interface can change in the future.
  optuna_warn(
[RTN] INICIO: busca de hiperparametros (Optuna)
[RTN] rtn/optuna > trial 0 INICIO: {"trainable_layers": 5, "warmup_steps": 300, "learning_rate": 0.0026159960682001554, "momentum": 0.9185585731063599, "weight_decay": 0.0002902988766898052, "grad_clip": 5.0, "batch_size": 4, "focal_alpha": 0.5, "focal_gamma": 2.0, "fg_iou": 0.4, "nms_thresh": 0.4, "merge_nms": 0.3}
[RTN] rtn/modelo > iniciando a construcao do retinanet R50-FPN v2
[RTN] rtn/modelo > backbone pre-treinado COCO: True
[RTN] INICIO: carregar o detector e o backbone ResNet-50
Downloading: "https://download.pytorch.org/models/retinanet_resnet50_fpn_v2_coco-5905b1c5.pth" to /root/.cache/torch/hub/checkpoints/retinanet_resnet50_fpn_v2_coco-5905b1c5.pth

  0%|          | 0.00/146M [00:00<?, ?B/s]
  1%|▏         | 1.88M/146M [00:00<00:08, 18.9MB/s]
  3%|▎         | 4.50M/146M [00:00<00:06, 23.8MB/s]
  5%|▍         | 7.12M/146M [00:00<00:05, 25.1MB/s]
  7%|▋         | 9.88M/146M [00:00<00:05, 26.5MB/s]
  9%|▊         | 12.5M/146M [00:00<00:05, 25.3MB/s]
 10%|█         | 15.0M/146M [00:00<00:05, 25.4MB/s]
 12%|█▏        | 17.5M/146M [00:00<00:05, 24.4MB/s]
 14%|█▎        | 19.9M/146M [00:00<00:05, 23.1MB/s]
 15%|█▌        | 22.1M/146M [00:00<00:05, 22.2MB/s]
 17%|█▋        | 24.4M/146M [00:01<00:05, 21.9MB/s]
 18%|█▊        | 26.5M/146M [00:01<00:05, 21.3MB/s]
 20%|█▉        | 28.6M/146M [00:01<00:05, 21.3MB/s]
 21%|██        | 30.8M/146M [00:01<00:05, 20.9MB/s]
 22%|██▏       | 32.8M/146M [00:01<00:05, 20.9MB/s]
 24%|██▍       | 34.8M/146M [00:01<00:05, 20.9MB/s]
 25%|██▌       | 36.8M/146M [00:01<00:05, 20.5MB/s]
 27%|██▋       | 38.8M/146M [00:01<00:05, 20.1MB/s]
 28%|██▊       | 40.8M/146M [00:01<00:05, 20.0MB/s]
 29%|██▉       | 42.8M/146M [00:02<00:05, 19.7MB/s]
 31%|███       | 44.8M/146M [00:02<00:05, 20.0MB/s]
 32%|███▏      | 46.8M/146M [00:02<00:05, 20.0MB/s]
 34%|███▍      | 49.9M/146M [00:02<00:04, 23.5MB/s]
 36%|███▋      | 53.1M/146M [00:02<00:03, 26.4MB/s]
 39%|███▊      | 56.2M/146M [00:02<00:03, 28.2MB/s]
 41%|████      | 59.5M/146M [00:02<00:03, 29.6MB/s]
 43%|████▎     | 62.9M/146M [00:02<00:02, 31.1MB/s]
 45%|████▌     | 65.9M/146M [00:02<00:02, 31.2MB/s]
 47%|████▋     | 69.0M/146M [00:02<00:02, 31.3MB/s]
 49%|████▉     | 72.2M/146M [00:03<00:02, 31.9MB/s]
 52%|█████▏    | 75.5M/146M [00:03<00:02, 32.3MB/s]
 54%|█████▍    | 79.0M/146M [00:03<00:02, 33.5MB/s]
 56%|█████▋    | 82.2M/146M [00:03<00:02, 31.0MB/s]
 58%|█████▊    | 85.2M/146M [00:03<00:02, 29.1MB/s]
 60%|██████    | 88.1M/146M [00:03<00:02, 26.8MB/s]
 62%|██████▏   | 90.8M/146M [00:03<00:02, 24.5MB/s]
 64%|██████▍   | 93.2M/146M [00:03<00:02, 23.9MB/s]
 65%|██████▌   | 95.6M/146M [00:04<00:02, 23.3MB/s]
 67%|██████▋   | 97.9M/146M [00:04<00:02, 22.3MB/s]
 69%|██████▊   | 100M/146M [00:04<00:02, 21.0MB/s] 
 70%|███████   | 102M/146M [00:04<00:02, 20.9MB/s]
 71%|███████▏  | 104M/146M [00:04<00:02, 20.9MB/s]
 73%|███████▎  | 106M/146M [00:04<00:02, 20.5MB/s]
 74%|███████▍  | 108M/146M [00:04<00:01, 20.4MB/s]
 76%|███████▌  | 110M/146M [00:04<00:01, 20.0MB/s]
 77%|███████▋  | 112M/146M [00:04<00:01, 20.0MB/s]
 78%|███████▊  | 114M/146M [00:05<00:01, 19.9MB/s]
 80%|███████▉  | 117M/146M [00:05<00:01, 21.0MB/s]
 81%|████████▏ | 119M/146M [00:05<00:01, 21.1MB/s]
 83%|████████▎ | 121M/146M [00:05<00:01, 20.1MB/s]
 84%|████████▍ | 123M/146M [00:05<00:01, 20.2MB/s]
 86%|████████▌ | 125M/146M [00:05<00:01, 20.4MB/s]
 87%|████████▋ | 127M/146M [00:05<00:00, 20.5MB/s]
 88%|████████▊ | 129M/146M [00:05<00:00, 20.5MB/s]
 90%|████████▉ | 131M/146M [00:05<00:00, 20.2MB/s]
 91%|█████████ | 133M/146M [00:05<00:00, 20.5MB/s]
 92%|█████████▏| 135M/146M [00:06<00:00, 20.1MB/s]
 94%|█████████▍| 137M/146M [00:06<00:00, 20.4MB/s]
 95%|█████████▌| 139M/146M [00:06<00:00, 20.1MB/s]
 97%|█████████▋| 141M/146M [00:06<00:00, 20.3MB/s]
 98%|█████████▊| 143M/146M [00:06<00:00, 20.2MB/s]
 99%|█████████▉| 145M/146M [00:06<00:00, 20.5MB/s]
100%|██████████| 146M/146M [00:06<00:00, 23.0MB/s]
[RTN] OK: carregar o detector e o backbone ResNet-50 | 14.1s
[RTN] INICIO: ajustar ancoras e cabeca de classificacao
[RTN] OK: ajustar ancoras e cabeca de classificacao | 0.0s
[RTN] rtn/modelo > ancoras: ((16, 20, 25), (32, 40, 51), (64, 81, 102), (128, 161, 203), (256, 323, 406)); classes=2 (inclui o fundo); camadas treinaveis do backbone=5
[RTN] rtn/modelo > entrada fixa em 640x640; score_thresh=0.05, nms_thresh=0.4, detections_per_img=300
[RTN] rtn/modelo > parametros: total=36,352,630, treinaveis=36,352,630
[RTN] rtn/modelo > construcao concluida
[RTN] rtn/exp > experimento centralizado criado
[RTN] rtn/exp > dispositivo selecionado: cpu
[RTN] rtn/exp > treinamento: epochs=2, lr=0.0026159960682001554, momentum=0.9185585731063599, weight_decay=0.0002902988766898052, warmup=300 passos + cosseno, grad_clip=5.0
[RTN] rtn/exp > avaliacao (protocolo da tese): IoU=0.1, limiar de score=0.5, NMS entre ladrilhos=0.3
[RTN] rtn/exp > checkpoint: /tmp/rtn_optuna_yu6ep8gp/trial_0.pt
[RTN] rtn/dados > montando o dataloader de treino: itens=1112, batch_size=4, shuffle=True, num_workers=0
[RTN] rtn/treino > inicio da epoca 1/2; lotes=278
[RTN] rtn/treino > scheduler: 556 passos, aquecimento=55, cosseno ate 2.62e-05
[RTN] rtn/treino > primeiro lote: tensor=(4, 3, 640, 640), caixas=[23, 26, 10, 23]
[RTN] rtn/modelo > primeiro forward: entrada=(3, 640, 640), modo=treino
/nfs/tmp/bernardozschaber/tbdatasettestandoupload/input/RetinaExperiment.py:233: UserWarning: Converting a tensor with requires_grad=True to a scalar may lead to unexpected behavior.
Consider using tensor.detach() first. (Triggered internally at /__w/pytorch/pytorch/torch/csrc/autograd/generated/python_variable_methods.cpp:820.)
  detalhes = ", ".join(f"{k}={float(v):.4f}" for k, v in perdas.items())
[RTN] rtn/treino > epoca 1/2, lote 25/278: loss=1.8226 (classification=1.2116, bbox_regression=0.6109), lr=1.19e-03
[RTN] rtn/treino > epoca 1/2, lote 50/278: loss=1.5123 (classification=0.9232, bbox_regression=0.5891), lr=2.38e-03
[RTN] rtn/treino > epoca 1/2, lote 75/278: loss=1.4510 (classification=0.8936, bbox_regression=0.5574), lr=2.61e-03
[RTN] rtn/treino > epoca 1/2, lote 100/278: loss=1.0643 (classification=0.5086, bbox_regression=0.5557), lr=2.56e-03
[RTN] rtn/treino > epoca 1/2, lote 125/278: loss=1.0269 (classification=0.4899, bbox_regression=0.5370), lr=2.49e-03
[RTN] rtn/treino > epoca 1/2, lote 150/278: loss=4.9777 (classification=4.5899, bbox_regression=0.3878), lr=2.39e-03
[RTN] rtn/treino > epoca 1/2, lote 175/278: loss=0.9984 (classification=0.5050, bbox_regression=0.4934), lr=2.27e-03
[RTN] rtn/treino > epoca 1/2, lote 200/278: loss=0.8730 (classification=0.3648, bbox_regression=0.5083), lr=2.12e-03
[RTN] rtn/treino > epoca 1/2, lote 225/278: loss=0.8745 (classification=0.4007, bbox_regression=0.4739), lr=1.95e-03
[RTN] rtn/treino > epoca 1/2, lote 250/278: loss=1.0229 (classification=0.5263, bbox_regression=0.4966), lr=1.76e-03
[RTN] rtn/treino > epoca 1/2, lote 275/278: loss=0.9052 (classification=0.4319, bbox_regression=0.4733), lr=1.57e-03
[RTN] rtn/treino > fim da epoca 1/2: loss_medio=1.2643, LOSS_CLASSIFICATION=0.7349, LOSS_BBOX_REGRESSION=0.5293, BOXES=13928.0000, lotes=278/278 (nao finitos=0), lr=1.54e-03
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=21, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=20, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=17, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=20, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=40, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=67, acertos(IoU 0.1)=24
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=21, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=10, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=27, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=76, acertos(IoU 0.1)=34
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=50, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=6, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=24, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=13, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=32, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=27, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=17, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=21, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=58, acertos(IoU 0.1)=30
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=53, acertos(IoU 0.1)=28
[RTN] rtn/optuna > trial 0 epoca 1/2: loss_treino=1.2643, F1=0.6307 (melhor 0.6307), F1@0.5=0.6307, AP_TESE=0.8051, AP_VOC=0.8451, limiar_val=0.65, 62598s
[RTN] rtn/dados > montando o dataloader de treino: itens=1112, batch_size=4, shuffle=True, num_workers=0
[RTN] rtn/treino > inicio da epoca 2/2; lotes=278
[RTN] rtn/treino > epoca 2/2, lote 25/278: loss=0.7507 (classification=0.2936, bbox_regression=0.4571), lr=1.34e-03
[RTN] rtn/treino > epoca 2/2, lote 50/278: loss=0.8810 (classification=0.4219, bbox_regression=0.4591), lr=1.14e-03
[RTN] rtn/treino > epoca 2/2, lote 75/278: loss=0.7804 (classification=0.3351, bbox_regression=0.4454), lr=9.41e-04
[RTN] rtn/treino > epoca 2/2, lote 100/278: loss=0.8346 (classification=0.3893, bbox_regression=0.4452), lr=7.52e-04
[RTN] rtn/treino > epoca 2/2, lote 125/278: loss=0.6690 (classification=0.2483, bbox_regression=0.4207), lr=5.78e-04
[RTN] rtn/treino > epoca 2/2, lote 150/278: loss=0.8426 (classification=0.3775, bbox_regression=0.4652), lr=4.21e-04
[RTN] rtn/treino > epoca 2/2, lote 175/278: loss=0.8641 (classification=0.3942, bbox_regression=0.4699), lr=2.87e-04
[RTN] rtn/treino > epoca 2/2, lote 200/278: loss=0.8218 (classification=0.3503, bbox_regression=0.4715), lr=1.78e-04
[RTN] rtn/treino > epoca 2/2, lote 225/278: loss=0.7409 (classification=0.3107, bbox_regression=0.4302), lr=9.70e-05
[RTN] rtn/treino > epoca 2/2, lote 250/278: loss=0.7431 (classification=0.3247, bbox_regression=0.4184), lr=4.61e-05
[RTN] rtn/treino > epoca 2/2, lote 275/278: loss=0.7978 (classification=0.3420, bbox_regression=0.4558), lr=2.64e-05
[RTN] rtn/treino > fim da epoca 2/2: loss_medio=0.8332, LOSS_CLASSIFICATION=0.3957, LOSS_BBOX_REGRESSION=0.4375, BOXES=13724.0000, lotes=278/278 (nao finitos=0), lr=2.62e-05
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=9, acertos(IoU 0.1)=8
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=18, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=30, acertos(IoU 0.1)=20
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=43, acertos(IoU 0.1)=27
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=27, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=2, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=11, acertos(IoU 0.1)=8
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=6, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=13, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=20
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=4, acertos(IoU 0.1)=3
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=35, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=33, acertos(IoU 0.1)=26
[RTN] rtn/optuna > trial 0 epoca 2/2: loss_treino=0.8332, F1=0.8093 (melhor 0.8093), F1@0.5=0.8093, AP_TESE=0.7813, AP_VOC=0.8841, limiar_val=0.55, 56247s
[RTN] rtn/optuna > trial 0 FIM: estado=COMPLETE, F1=0.8093, 1981.0 min, pico VRAM=? MiB; melhor ate agora: trial 0 = 0.8093
[RTN] OK: busca de hiperparametros (Optuna) | 118859.9s
[RTN] rtn/optuna > busca encerrada: 1 trials, estados={'COMPLETE': 1}
[RTN] rtn/optuna > top 1: trial 0 F1=0.8093 {"learning_rate": 0.0026159960682001554, "momentum": 0.9185585731063599, "weight_decay": 0.0002902988766898052, "grad_clip": 5.0, "batch_size": 4, "focal_alpha": 0.5, "focal_gamma": 2.0, "fg_iou": 0.4, "nms_thresh": 0.4, "merge_nms": 0.3}
[RTN] rtn/optuna > importancia nao calculada: ValueError: Cannot evaluate parameter importances with only a single trial.
[RTN] rtn/optuna > melhor configuracao (trial 0): {"trainable_layers": 5, "warmup_steps": 300, "learning_rate": 0.0026159960682001554, "momentum": 0.9185585731063599, "weight_decay": 0.0002902988766898052, "grad_clip": 5.0, "batch_size": 4, "focal_alpha": 0.5, "focal_gamma": 2.0, "fg_iou": 0.4, "nms_thresh": 0.4, "merge_nms": 0.3}
[RTN] INICIO: construcao do modelo final (2 epocas)
[RTN] rtn/modelo > iniciando a construcao do retinanet R50-FPN v2
[RTN] rtn/modelo > backbone pre-treinado COCO: True
[RTN] INICIO: carregar o detector e o backbone ResNet-50
[RTN] OK: carregar o detector e o backbone ResNet-50 | 6.0s
[RTN] INICIO: ajustar ancoras e cabeca de classificacao
[RTN] OK: ajustar ancoras e cabeca de classificacao | 0.3s
[RTN] rtn/modelo > ancoras: ((16, 20, 25), (32, 40, 51), (64, 81, 102), (128, 161, 203), (256, 323, 406)); classes=2 (inclui o fundo); camadas treinaveis do backbone=5
[RTN] rtn/modelo > entrada fixa em 640x640; score_thresh=0.05, nms_thresh=0.4, detections_per_img=300
[RTN] rtn/modelo > parametros: total=36,352,630, treinaveis=36,352,630
[RTN] rtn/modelo > construcao concluida
[RTN] rtn/exp > experimento centralizado criado
[RTN] rtn/exp > dispositivo selecionado: cpu
[RTN] rtn/exp > treinamento: epochs=2, lr=0.0026159960682001554, momentum=0.9185585731063599, weight_decay=0.0002902988766898052, warmup=300 passos + cosseno, grad_clip=5.0
[RTN] rtn/exp > avaliacao (protocolo da tese): IoU=0.1, limiar de score=0.5, NMS entre ladrilhos=0.3
[RTN] rtn/exp > checkpoint: /output/retinanet_bacilos.pt
[RTN] OK: construcao do modelo final (2 epocas) | 6.2s
[RTN] INICIO: treino final (Experiment.run)
[RTN] Starting Centralized Training
[RTN] Model training started
[RTN] rtn/dados > montando o dataloader de treino: itens=1112, batch_size=4, shuffle=True, num_workers=0
[RTN] rtn/treino > inicio da epoca 1/2; lotes=278
[RTN] rtn/treino > scheduler: 556 passos, aquecimento=55, cosseno ate 2.62e-05
[RTN] rtn/treino > primeiro lote: tensor=(4, 3, 640, 640), caixas=[23, 26, 10, 23]
[RTN] rtn/modelo > primeiro forward: entrada=(3, 640, 640), modo=treino
[RTN] rtn/treino > epoca 1/2, lote 25/278: loss=1.8226 (classification=1.2116, bbox_regression=0.6109), lr=1.19e-03
[RTN] rtn/treino > epoca 1/2, lote 50/278: loss=1.5123 (classification=0.9232, bbox_regression=0.5891), lr=2.38e-03
[RTN] rtn/treino > epoca 1/2, lote 75/278: loss=1.4510 (classification=0.8936, bbox_regression=0.5574), lr=2.61e-03
[RTN] rtn/treino > epoca 1/2, lote 100/278: loss=1.0643 (classification=0.5086, bbox_regression=0.5557), lr=2.56e-03
[RTN] rtn/treino > epoca 1/2, lote 125/278: loss=1.0269 (classification=0.4899, bbox_regression=0.5370), lr=2.49e-03
[RTN] rtn/treino > epoca 1/2, lote 150/278: loss=4.9777 (classification=4.5899, bbox_regression=0.3878), lr=2.39e-03
[RTN] rtn/treino > epoca 1/2, lote 175/278: loss=0.9984 (classification=0.5050, bbox_regression=0.4934), lr=2.27e-03
[RTN] rtn/treino > epoca 1/2, lote 200/278: loss=0.8730 (classification=0.3648, bbox_regression=0.5083), lr=2.12e-03
[RTN] rtn/treino > epoca 1/2, lote 225/278: loss=0.8745 (classification=0.4007, bbox_regression=0.4739), lr=1.95e-03
[RTN] rtn/treino > epoca 1/2, lote 250/278: loss=1.0229 (classification=0.5263, bbox_regression=0.4966), lr=1.76e-03
