━━━ Pod: kvol-tbdataset2-main-0 ━━━
[volcanopy] /output   -> /nfs/tmp/bernardozschaber/tbdataset2/output
[volcanopy] /workspace -> /nfs/tmp/bernardozschaber/tbdataset2/input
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
   ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 2.0/2.0 MB 24.5 MB/s eta 0:00:00
Downloading setuptools-84.2.1-py3-none-any.whl (876 kB)
   ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 876.3/876.3 kB 42.5 MB/s eta 0:00:00
Downloading wheel-0.48.0-py3-none-any.whl (33 kB)
Downloading packaging-26.4-py3-none-any.whl (140 kB)
   ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 140.0/140.0 kB 33.9 MB/s eta 0:00:00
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
Collecting optuna<5,>=4.0 (from -r requirements.txt (line 9))
  Downloading optuna-4.9.0-py3-none-any.whl.metadata (15 kB)
Collecting scikit-learn (from -r requirements.txt (line 10))
  Downloading scikit_learn-1.9.1-cp311-cp311-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl.metadata (9.3 kB)
Collecting filelock (from torch==2.14.1+cu126->-r requirements.txt (line 4))
  Downloading filelock-4.3.3-py3-none-any.whl.metadata (2.3 kB)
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
     ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 706.8/706.8 MB 20.0 MB/s  0:00:33
Collecting nvidia-cusparselt-cu12==0.7.1 (from torch==2.14.1+cu126->-r requirements.txt (line 4))
  Downloading nvidia_cusparselt_cu12-0.7.1-py3-none-manylinux2014_x86_64.whl (287.2 MB)
     ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 287.2/287.2 MB 20.8 MB/s  0:00:13
Collecting nvidia-nccl-cu12==2.29.3 (from torch==2.14.1+cu126->-r requirements.txt (line 4))
  Downloading nvidia_nccl_cu12-2.29.3-py3-none-manylinux_2_18_x86_64.whl (289.8 MB)
     ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 289.8/289.8 MB 20.1 MB/s  0:00:15
Collecting nvidia-nvshmem-cu12==3.4.5 (from torch==2.14.1+cu126->-r requirements.txt (line 4))
  Downloading nvidia_nvshmem_cu12-3.4.5-py3-none-manylinux2014_x86_64.manylinux_2_17_x86_64.whl (139.1 MB)
     ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 139.1/139.1 MB 20.0 MB/s  0:00:06
Collecting nvidia-nvjitlink-cu12<13,>=12.6.85 (from torch==2.14.1+cu126->-r requirements.txt (line 4))
  Downloading nvidia_nvjitlink_cu12-12.9.86-py3-none-manylinux2010_x86_64.manylinux_2_12_x86_64.whl (39.7 MB)
     ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 39.7/39.7 MB 20.1 MB/s  0:00:01
Collecting triton~=3.8.0 (from torch==2.14.1+cu126->-r requirements.txt (line 4))
  Downloading triton-3.8.0-cp311-cp311-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl.metadata (978 bytes)
Collecting pillow!=8.3.*,>=5.3.0 (from torchvision==0.29.1+cu126->-r requirements.txt (line 5))
  Downloading pillow-13.0.0-cp311-cp311-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl.metadata (9.1 kB)
Collecting nvidia-cublas-cu12==12.6.4.1.* (from cuda-toolkit[cublas,cudart,cufft,cufile,cupti,curand,cusolver,cusparse,nvrtc,nvtx]==12.6.3; platform_system == "Linux"->torch==2.14.1+cu126->-r requirements.txt (line 4))
  Downloading nvidia_cublas_cu12-12.6.4.1-py3-none-manylinux2014_x86_64.manylinux_2_17_x86_64.whl (393.1 MB)
     ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 393.1/393.1 MB 14.5 MB/s  0:00:23
Collecting nvidia-cuda-runtime-cu12==12.6.77.* (from cuda-toolkit[cublas,cudart,cufft,cufile,cupti,curand,cusolver,cusparse,nvrtc,nvtx]==12.6.3; platform_system == "Linux"->torch==2.14.1+cu126->-r requirements.txt (line 4))
  Downloading nvidia_cuda_runtime_cu12-12.6.77-py3-none-manylinux2014_x86_64.manylinux_2_17_x86_64.whl (897 kB)
     ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 897.7/897.7 kB 23.2 MB/s  0:00:00
Collecting nvidia-cufft-cu12==11.3.0.4.* (from cuda-toolkit[cublas,cudart,cufft,cufile,cupti,curand,cusolver,cusparse,nvrtc,nvtx]==12.6.3; platform_system == "Linux"->torch==2.14.1+cu126->-r requirements.txt (line 4))
  Downloading nvidia_cufft_cu12-11.3.0.4-py3-none-manylinux2014_x86_64.manylinux_2_17_x86_64.whl (200.2 MB)
     ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 200.2/200.2 MB 23.6 MB/s  0:00:08
Collecting nvidia-cufile-cu12==1.11.1.6.* (from cuda-toolkit[cublas,cudart,cufft,cufile,cupti,curand,cusolver,cusparse,nvrtc,nvtx]==12.6.3; platform_system == "Linux"->torch==2.14.1+cu126->-r requirements.txt (line 4))
  Downloading nvidia_cufile_cu12-1.11.1.6-py3-none-manylinux2014_x86_64.manylinux_2_17_x86_64.whl (1.1 MB)
     ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 1.1/1.1 MB 24.8 MB/s  0:00:00
Collecting nvidia-cuda-cupti-cu12==12.6.80.* (from cuda-toolkit[cublas,cudart,cufft,cufile,cupti,curand,cusolver,cusparse,nvrtc,nvtx]==12.6.3; platform_system == "Linux"->torch==2.14.1+cu126->-r requirements.txt (line 4))
  Downloading nvidia_cuda_cupti_cu12-12.6.80-py3-none-manylinux2014_x86_64.manylinux_2_17_x86_64.whl (8.9 MB)
     ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 8.9/8.9 MB 22.8 MB/s  0:00:00
Collecting nvidia-curand-cu12==10.3.7.77.* (from cuda-toolkit[cublas,cudart,cufft,cufile,cupti,curand,cusolver,cusparse,nvrtc,nvtx]==12.6.3; platform_system == "Linux"->torch==2.14.1+cu126->-r requirements.txt (line 4))
  Downloading nvidia_curand_cu12-10.3.7.77-py3-none-manylinux2014_x86_64.manylinux_2_17_x86_64.whl (56.3 MB)
     ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 56.3/56.3 MB 23.0 MB/s  0:00:02
Collecting nvidia-cusolver-cu12==11.7.1.2.* (from cuda-toolkit[cublas,cudart,cufft,cufile,cupti,curand,cusolver,cusparse,nvrtc,nvtx]==12.6.3; platform_system == "Linux"->torch==2.14.1+cu126->-r requirements.txt (line 4))
  Downloading nvidia_cusolver_cu12-11.7.1.2-py3-none-manylinux2014_x86_64.manylinux_2_17_x86_64.whl (158.2 MB)
     ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 158.2/158.2 MB 17.7 MB/s  0:00:08
Collecting nvidia-cusparse-cu12==12.5.4.2.* (from cuda-toolkit[cublas,cudart,cufft,cufile,cupti,curand,cusolver,cusparse,nvrtc,nvtx]==12.6.3; platform_system == "Linux"->torch==2.14.1+cu126->-r requirements.txt (line 4))
  Downloading nvidia_cusparse_cu12-12.5.4.2-py3-none-manylinux2014_x86_64.manylinux_2_17_x86_64.whl (216.6 MB)
     ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 216.6/216.6 MB 22.2 MB/s  0:00:09
Collecting nvidia-cuda-nvrtc-cu12==12.6.85.* (from cuda-toolkit[cublas,cudart,cufft,cufile,cupti,curand,cusolver,cusparse,nvrtc,nvtx]==12.6.3; platform_system == "Linux"->torch==2.14.1+cu126->-r requirements.txt (line 4))
  Downloading nvidia_cuda_nvrtc_cu12-12.6.85-py3-none-manylinux2010_x86_64.manylinux_2_12_x86_64.whl (23.6 MB)
     ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 23.6/23.6 MB 10.4 MB/s  0:00:02
Collecting nvidia-nvtx-cu12==12.6.77.* (from cuda-toolkit[cublas,cudart,cufft,cufile,cupti,curand,cusolver,cusparse,nvrtc,nvtx]==12.6.3; platform_system == "Linux"->torch==2.14.1+cu126->-r requirements.txt (line 4))
  Downloading nvidia_nvtx_cu12-12.6.77-py3-none-manylinux2014_x86_64.manylinux_2_17_x86_64.whl (89 kB)
Collecting alembic>=1.5.0 (from optuna<5,>=4.0->-r requirements.txt (line 9))
  Downloading alembic-1.20.1-py3-none-any.whl.metadata (7.3 kB)
Collecting colorlog (from optuna<5,>=4.0->-r requirements.txt (line 9))
  Downloading colorlog-6.12.0-py3-none-any.whl.metadata (11 kB)
Requirement already satisfied: packaging>=20.0 in /tmp/venv/lib/python3.11/site-packages (from optuna<5,>=4.0->-r requirements.txt (line 9)) (26.4)
Collecting sqlalchemy>=1.4.2 (from optuna<5,>=4.0->-r requirements.txt (line 9))
  Downloading sqlalchemy-2.1.10-cp311-cp311-manylinux2014_x86_64.manylinux_2_17_x86_64.manylinux_2_28_x86_64.whl.metadata (9.7 kB)
Collecting tqdm (from optuna<5,>=4.0->-r requirements.txt (line 9))
  Downloading tqdm-4.70.1-py3-none-any.whl.metadata (57 kB)
Collecting PyYAML (from optuna<5,>=4.0->-r requirements.txt (line 9))
  Downloading pyyaml-6.0.4-cp311-cp311-manylinux2014_x86_64.manylinux_2_17_x86_64.manylinux_2_28_x86_64.whl.metadata (2.3 kB)
Collecting cuda-pathfinder~=1.1 (from cuda-bindings<13,>=12.9.4->torch==2.14.1+cu126->-r requirements.txt (line 4))
  Downloading cuda_pathfinder-1.9.1-py3-none-any.whl.metadata (1.9 kB)
Collecting python-dateutil>=2.9.0 (from pandas->-r requirements.txt (line 7))
  Downloading python_dateutil-4.0.0-py3-none-any.whl.metadata (7.3 kB)
Collecting scipy>=1.10.0 (from scikit-learn->-r requirements.txt (line 10))
  Downloading scipy-1.17.1-cp311-cp311-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl.metadata (62 kB)
Collecting joblib>=1.4.0 (from scikit-learn->-r requirements.txt (line 10))
  Downloading joblib-1.6.0-py3-none-any.whl.metadata (6.5 kB)
Collecting narwhals>=2.0.1 (from scikit-learn->-r requirements.txt (line 10))
  Downloading narwhals-2.30.0-py3-none-any.whl.metadata (15 kB)
Collecting threadpoolctl>=3.5.0 (from scikit-learn->-r requirements.txt (line 10))
  Downloading threadpoolctl-3.8.0-py3-none-any.whl.metadata (29 kB)
Collecting Mako (from alembic>=1.5.0->optuna<5,>=4.0->-r requirements.txt (line 9))
  Downloading mako-1.4.3-py3-none-any.whl.metadata (2.9 kB)
Collecting cloudpickle>=3.0 (from joblib>=1.4.0->scikit-learn->-r requirements.txt (line 10))
  Downloading cloudpickle-3.1.3-py3-none-any.whl.metadata (7.1 kB)
Collecting tzdata (from python-dateutil>=2.9.0->pandas->-r requirements.txt (line 7))
  Downloading tzdata-2026.6-py2.py3-none-any.whl.metadata (1.4 kB)
Collecting mpmath<1.4,>=1.1.0 (from sympy>=1.13.3->torch==2.14.1+cu126->-r requirements.txt (line 4))
  Downloading mpmath-1.3.0-py3-none-any.whl.metadata (8.6 kB)
Collecting MarkupSafe>=2.0 (from jinja2->torch==2.14.1+cu126->-r requirements.txt (line 4))
  Downloading markupsafe-3.0.4-cp311-cp311-manylinux2014_x86_64.manylinux_2_17_x86_64.manylinux_2_28_x86_64.whl.metadata (2.7 kB)
Downloading torch-2.14.1%2Bcu126-cp311-cp311-manylinux_2_28_x86_64.whl (869.1 MB)
   ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 869.1/869.1 MB 34.8 MB/s  0:00:23
Downloading torchvision-0.29.1%2Bcu126-cp311-cp311-manylinux_2_28_x86_64.whl (7.2 MB)
   ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 7.2/7.2 MB 31.1 MB/s  0:00:00
Downloading optuna-4.9.0-py3-none-any.whl (425 kB)
Downloading cuda_bindings-12.9.11-cp311-cp311-manylinux_2_24_x86_64.manylinux_2_28_x86_64.whl (6.0 MB)
   ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 6.0/6.0 MB 37.1 MB/s  0:00:00
Downloading cuda_pathfinder-1.9.1-py3-none-any.whl (63 kB)
Downloading triton-3.8.0-cp311-cp311-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl (246.8 MB)
   ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 246.8/246.8 MB 33.2 MB/s  0:00:07
Downloading numpy-2.4.6-cp311-cp311-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl (16.9 MB)
   ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 16.9/16.9 MB 36.3 MB/s  0:00:00
Downloading pandas-3.1.2-cp311-cp311-manylinux_2_24_x86_64.manylinux_2_28_x86_64.whl (12.4 MB)
   ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 12.4/12.4 MB 34.9 MB/s  0:00:00
Downloading opencv_python_headless-5.1.0.95-cp37-abi3-manylinux_2_28_x86_64.whl (63.7 MB)
   ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 63.7/63.7 MB 39.1 MB/s  0:00:01
Downloading scikit_learn-1.9.1-cp311-cp311-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl (9.3 MB)
   ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 9.3/9.3 MB 35.7 MB/s  0:00:00
Downloading alembic-1.20.1-py3-none-any.whl (270 kB)
Downloading fsspec-2026.9.0-py3-none-any.whl (221 kB)
Downloading joblib-1.6.0-py3-none-any.whl (306 kB)
Downloading cloudpickle-3.1.3-py3-none-any.whl (22 kB)
Downloading narwhals-2.30.0-py3-none-any.whl (510 kB)
Downloading networkx-3.6.1-py3-none-any.whl (2.1 MB)
   ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 2.1/2.1 MB 33.4 MB/s  0:00:00
Downloading pillow-13.0.0-cp311-cp311-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl (7.1 MB)
   ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 7.1/7.1 MB 21.3 MB/s  0:00:00
Downloading python_dateutil-4.0.0-py3-none-any.whl (92 kB)
Downloading scipy-1.17.1-cp311-cp311-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl (35.3 MB)
   ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 35.3/35.3 MB 41.4 MB/s  0:00:00
Downloading sqlalchemy-2.1.10-cp311-cp311-manylinux2014_x86_64.manylinux_2_17_x86_64.manylinux_2_28_x86_64.whl (4.7 MB)
   ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 4.7/4.7 MB 32.3 MB/s  0:00:00
Downloading sympy-1.14.0-py3-none-any.whl (6.3 MB)
   ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 6.3/6.3 MB 35.7 MB/s  0:00:00
Downloading mpmath-1.3.0-py3-none-any.whl (536 kB)
   ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 536.2/536.2 kB 24.6 MB/s  0:00:00
Downloading threadpoolctl-3.8.0-py3-none-any.whl (32 kB)
Downloading typing_extensions-4.16.0-py3-none-any.whl (45 kB)
Downloading colorlog-6.12.0-py3-none-any.whl (12 kB)
Downloading filelock-4.3.3-py3-none-any.whl (245 kB)
Downloading jinja2-3.1.6-py3-none-any.whl (134 kB)
Downloading markupsafe-3.0.4-cp311-cp311-manylinux2014_x86_64.manylinux_2_17_x86_64.manylinux_2_28_x86_64.whl (22 kB)
Downloading mako-1.4.3-py3-none-any.whl (80 kB)
Downloading pyyaml-6.0.4-cp311-cp311-manylinux2014_x86_64.manylinux_2_17_x86_64.manylinux_2_28_x86_64.whl (828 kB)
   ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 828.0/828.0 kB 34.2 MB/s  0:00:00
Downloading tqdm-4.70.1-py3-none-any.whl (80 kB)
Downloading tzdata-2026.6-py2.py3-none-any.whl (348 kB)
Installing collected packages: nvidia-cusparselt-cu12, mpmath, cuda-toolkit, tzdata, typing-extensions, triton, tqdm, threadpoolctl, sympy, PyYAML, pillow, nvidia-nvtx-cu12, nvidia-nvshmem-cu12, nvidia-nvjitlink-cu12, nvidia-nccl-cu12, nvidia-curand-cu12, nvidia-cufile-cu12, nvidia-cuda-runtime-cu12, nvidia-cuda-nvrtc-cu12, nvidia-cuda-cupti-cu12, nvidia-cublas-cu12, numpy, networkx, narwhals, MarkupSafe, fsspec, filelock, cuda-pathfinder, colorlog, cloudpickle, sqlalchemy, scipy, python-dateutil, opencv-python-headless, nvidia-cusparse-cu12, nvidia-cufft-cu12, nvidia-cudnn-cu12, Mako, joblib, jinja2, cuda-bindings, scikit-learn, pandas, nvidia-cusolver-cu12, alembic, optuna, torch, torchvision

Successfully installed Mako-1.4.3 MarkupSafe-3.0.4 PyYAML-6.0.4 alembic-1.20.1 cloudpickle-3.1.3 colorlog-6.12.0 cuda-bindings-12.9.11 cuda-pathfinder-1.9.1 cuda-toolkit-12.6.3 filelock-4.3.3 fsspec-2026.9.0 jinja2-3.1.6 joblib-1.6.0 mpmath-1.3.0 narwhals-2.30.0 networkx-3.6.1 numpy-2.4.6 nvidia-cublas-cu12-12.6.4.1 nvidia-cuda-cupti-cu12-12.6.80 nvidia-cuda-nvrtc-cu12-12.6.85 nvidia-cuda-runtime-cu12-12.6.77 nvidia-cudnn-cu12-9.10.2.21 nvidia-cufft-cu12-11.3.0.4 nvidia-cufile-cu12-1.11.1.6 nvidia-curand-cu12-10.3.7.77 nvidia-cusolver-cu12-11.7.1.2 nvidia-cusparse-cu12-12.5.4.2 nvidia-cusparselt-cu12-0.7.1 nvidia-nccl-cu12-2.29.3 nvidia-nvjitlink-cu12-12.9.86 nvidia-nvshmem-cu12-3.4.5 nvidia-nvtx-cu12-12.6.77 opencv-python-headless-5.1.0.95 optuna-4.9.0 pandas-3.1.2 pillow-13.0.0 python-dateutil-4.0.0 scikit-learn-1.9.1 scipy-1.17.1 sqlalchemy-2.1.10 sympy-1.14.0 threadpoolctl-3.8.0 torch-2.14.1+cu126 torchvision-0.29.1+cu126 tqdm-4.70.1 triton-3.8.0 typing-extensions-4.16.0 tzdata-2026.6
[volcanopy] Running custom command...
[volcanopy] stdout/stderr também sendo gravado em /output/output.txt
[RTN] rtn/run > experimento de hiperparametros: retinanet-optunaFocalF1-flautim2
[RTN] rtn/run > ambiente | python=3.11.18 torch=2.14.1+cu126 cuda=True cwd=/nfs/tmp/bernardozschaber/tbdataset2/input codigo=/nfs/tmp/bernardozschaber/tbdataset2/input output=/output
[RTN] rtn/run > gpu: NVIDIA H200 MIG 1g.18gb; VRAM livre=15.9/16.0 GiB
[RTN] rtn/run > arquivos na pasta do codigo: ['.DS_Store', '.ready', 'Dataset', 'RetinaDataset.py', 'RetinaExperiment.py', 'RetinaModel.py', '__pycache__', 'fl_common.py', 'main.py', 'requirements.txt']
[RTN] rtn/run > variaveis RETINA_*: {'RETINA_EPOCHS': '2', 'RETINA_OPTUNA_TRIALS': '1', 'RETINA_TRIAL_EPOCHS': '2'}
[RTN] INICIO: importar o optuna
[RTN] rtn/optuna > versao 4.9.0
[RTN] OK: importar o optuna | 0.0s
[RTN] rtn/run > pasta do dataset: /nfs/tmp/bernardozschaber/tbdataset2/input/Dataset | conteudo=['Annotation.csv', 'images', 'view.py']; imagens .jpg em images/=500
[RTN] INICIO: construcao do Dataset
[RTN] rtn/dados > inicializando o dataset de bacilos
[RTN] rtn/dados > configuracao: tile_size=640, tile_overlap=128, crops_por_imagem=8, batch_size=4, num_workers=0, shuffle=True, semente=42, max_images=todas
[RTN] INICIO: localizar o dataset no disco
[RTN] rtn/dados > procurando o dataset a partir de: /nfs/tmp/bernardozschaber/tbdataset2/input/Dataset
[RTN] rtn/dados >   diretorio existe: /nfs | 2 item(ns): .migracao, tmp
[RTN] rtn/dados >   diretorio existe: /nfs/tmp | 38 item(ns): abraao-couto, allana-tavares, ana-teste, arthur-faria, beatriz@fl, bernardoloeseramaral, bernardozschaber, beto-teste ...
[RTN] rtn/dados >   diretorio existe: /nfs/tmp/bernardozschaber | 38 item(ns): .keep, 1111111, 1again, 22222222, 2again, 333333333, 3again, 4444444 ...
[RTN] rtn/dados >   diretorio existe: /nfs/tmp/bernardozschaber/tbdataset2 | 2 item(ns): input, output
[RTN] rtn/dados >   diretorio existe: /nfs/tmp/bernardozschaber/tbdataset2/input | 10 item(ns): .DS_Store, .ready, Dataset, RetinaDataset.py, RetinaExperiment.py, RetinaModel.py, __pycache__, fl_common.py ...
[RTN] rtn/dados >   diretorio existe: /nfs/tmp/bernardozschaber/tbdataset2/input/Dataset | 3 item(ns): Annotation.csv, images, view.py
[RTN] rtn/dados > caminho do dataset encontrado | annotation=/nfs/tmp/bernardozschaber/tbdataset2/input/Dataset/Annotation.csv images=/nfs/tmp/bernardozschaber/tbdataset2/input/Dataset/images
[RTN] OK: localizar o dataset no disco | 0.0s
[RTN] INICIO: indexar as imagens recursivamente
[RTN] rtn/dados > arquivos indexados: 500; nomes repetidos ignorados=0
[RTN] OK: indexar as imagens recursivamente | 0.0s
[RTN] INICIO: ler o Annotation.csv
[RTN] rtn/dados > lendo anotacoes em /nfs/tmp/bernardozschaber/tbdataset2/input/Dataset/Annotation.csv (113694 bytes)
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
[RTN] OK: validar e carregar as imagens anotadas | 5.8s
[RTN] INICIO: montar os splits treino/validacao/teste
[RTN] rtn/dados > cruzamento anotacoes x imagens: encontradas=199, ausentes=1
[RTN] rtn/dados > split sem sobreposicao: treino=139, validacao=20, teste=40, semente=42, limite=todas
[RTN] rtn/dados > particoes pytorch criadas: treino=139 imagens (1112 recortes/epoca), validacao=20 imagens (108 ladrilhos), teste=40 imagens (208 ladrilhos)
[RTN] OK: montar os splits treino/validacao/teste | 0.2s
[RTN] OK: construcao do Dataset | 6.0s
[RTN] rtn/optuna > busca: 1 trials x 2 epocas (validacao a cada 2), timeout=10.0h, objetivo=F1 na validacao, resultados em /output/optuna
/tmp/venv/lib/python3.11/site-packages/optuna/_experimental.py:33: ExperimentalWarning: Argument ``multivariate`` is an experimental feature. The interface can change in the future.
  optuna_warn(
[RTN] INICIO: busca de hiperparametros (Optuna)
[RTN] rtn/optuna > trial 0 INICIO: {"trainable_layers": 5, "warmup_steps": 300, "learning_rate": 0.0026159960682001554, "momentum": 0.9185585731063599, "weight_decay": 0.0002902988766898052, "grad_clip": 5.0, "batch_size": 4, "focal_alpha": 0.5, "focal_gamma": 2.0, "fg_iou": 0.4, "nms_thresh": 0.4, "merge_nms": 0.3}
[RTN] rtn/modelo > iniciando a construcao do retinanet R50-FPN v2
[RTN] rtn/modelo > backbone pre-treinado COCO: True
[RTN] INICIO: carregar o detector e o backbone ResNet-50
Downloading: "https://download.pytorch.org/models/retinanet_resnet50_fpn_v2_coco-5905b1c5.pth" to /root/.cache/torch/hub/checkpoints/retinanet_resnet50_fpn_v2_coco-5905b1c5.pth

  0%|          | 0.00/146M [00:00<?, ?B/s]
  0%|          | 128k/146M [00:00<04:20, 587kB/s]
  0%|          | 256k/146M [00:00<02:58, 855kB/s]
  0%|          | 384k/146M [00:00<02:34, 989kB/s]
  1%|          | 768k/146M [00:00<01:20, 1.89MB/s]
  1%|          | 1.62M/146M [00:00<00:38, 3.96MB/s]
  2%|▏         | 3.12M/146M [00:00<00:20, 7.26MB/s]
  4%|▍         | 5.50M/146M [00:00<00:12, 12.3MB/s]
  5%|▌         | 8.00M/146M [00:00<00:08, 16.2MB/s]
  7%|▋         | 10.4M/146M [00:01<00:07, 18.6MB/s]
  9%|▉         | 12.9M/146M [00:01<00:06, 20.6MB/s]
 11%|█         | 15.4M/146M [00:01<00:06, 22.0MB/s]
 12%|█▏        | 18.0M/146M [00:01<00:05, 23.3MB/s]
 14%|█▍        | 20.4M/146M [00:01<00:05, 23.7MB/s]
 16%|█▌        | 22.8M/146M [00:01<00:05, 24.0MB/s]
 17%|█▋        | 25.1M/146M [00:01<00:05, 24.2MB/s]
 19%|█▉        | 27.6M/146M [00:01<00:05, 24.5MB/s]
 21%|██        | 30.4M/146M [00:01<00:04, 25.7MB/s]
 23%|██▎       | 33.0M/146M [00:02<00:04, 26.1MB/s]
 24%|██▍       | 35.5M/146M [00:02<00:04, 25.6MB/s]
 26%|██▌       | 38.0M/146M [00:02<00:04, 25.7MB/s]
 28%|██▊       | 40.6M/146M [00:02<00:04, 25.8MB/s]
 30%|██▉       | 43.1M/146M [00:02<00:04, 24.8MB/s]
 31%|███       | 45.5M/146M [00:02<00:04, 24.4MB/s]
 33%|███▎      | 48.0M/146M [00:02<00:04, 24.7MB/s]
 34%|███▍      | 50.4M/146M [00:02<00:04, 24.1MB/s]
 36%|███▌      | 52.9M/146M [00:02<00:03, 24.6MB/s]
 38%|███▊      | 55.2M/146M [00:02<00:03, 24.6MB/s]
 40%|███▉      | 57.8M/146M [00:03<00:03, 25.0MB/s]
 41%|████▏     | 60.2M/146M [00:03<00:03, 25.2MB/s]
 43%|████▎     | 62.8M/146M [00:03<00:03, 25.2MB/s]
 45%|████▍     | 65.2M/146M [00:03<00:03, 25.2MB/s]
 46%|████▋     | 67.9M/146M [00:03<00:03, 25.7MB/s]
 48%|████▊     | 70.4M/146M [00:03<00:03, 24.9MB/s]
 50%|████▉     | 72.9M/146M [00:03<00:03, 24.5MB/s]
 52%|█████▏    | 75.4M/146M [00:03<00:03, 24.7MB/s]
 53%|█████▎    | 77.8M/146M [00:03<00:02, 24.4MB/s]
 55%|█████▌    | 80.4M/146M [00:04<00:02, 25.0MB/s]
 57%|█████▋    | 82.9M/146M [00:04<00:02, 24.7MB/s]
 58%|█████▊    | 85.2M/146M [00:04<00:02, 24.5MB/s]
 60%|██████    | 88.0M/146M [00:04<00:02, 25.6MB/s]
 62%|██████▏   | 90.6M/146M [00:04<00:02, 25.8MB/s]
 64%|██████▍   | 93.6M/146M [00:04<00:02, 27.4MB/s]
 66%|██████▌   | 96.2M/146M [00:04<00:01, 26.6MB/s]
 68%|██████▊   | 98.9M/146M [00:04<00:01, 26.2MB/s]
 70%|██████▉   | 102M/146M [00:04<00:01, 25.6MB/s] 
 71%|███████   | 104M/146M [00:04<00:01, 25.2MB/s]
 73%|███████▎  | 106M/146M [00:05<00:01, 24.9MB/s]
 75%|███████▍  | 109M/146M [00:05<00:01, 24.8MB/s]
 76%|███████▋  | 112M/146M [00:05<00:01, 25.3MB/s]
 78%|███████▊  | 114M/146M [00:05<00:01, 25.6MB/s]
 80%|████████  | 117M/146M [00:05<00:01, 26.1MB/s]
 82%|████████▏ | 119M/146M [00:05<00:01, 26.1MB/s]
 84%|████████▎ | 122M/146M [00:05<00:00, 26.2MB/s]
 85%|████████▌ | 124M/146M [00:05<00:00, 25.6MB/s]
 87%|████████▋ | 127M/146M [00:05<00:00, 25.5MB/s]
 89%|████████▊ | 130M/146M [00:06<00:00, 25.5MB/s]
 90%|█████████ | 132M/146M [00:06<00:00, 25.5MB/s]
 92%|█████████▏| 134M/146M [00:06<00:00, 25.2MB/s]
 94%|█████████▍| 137M/146M [00:06<00:00, 25.3MB/s]
 96%|█████████▌| 140M/146M [00:06<00:00, 24.7MB/s]
 97%|█████████▋| 142M/146M [00:06<00:00, 25.0MB/s]
 99%|█████████▉| 144M/146M [00:06<00:00, 25.2MB/s]
100%|██████████| 146M/146M [00:06<00:00, 22.8MB/s]
[RTN] OK: carregar o detector e o backbone ResNet-50 | 11.1s
[RTN] INICIO: ajustar ancoras e cabeca de classificacao
[RTN] OK: ajustar ancoras e cabeca de classificacao | 0.0s
[RTN] rtn/modelo > ancoras: ((16, 20, 25), (32, 40, 51), (64, 81, 102), (128, 161, 203), (256, 323, 406)); classes=2 (inclui o fundo); camadas treinaveis do backbone=5
[RTN] rtn/modelo > entrada fixa em 640x640; score_thresh=0.05, nms_thresh=0.4, detections_per_img=300
[RTN] rtn/modelo > parametros: total=36,352,630, treinaveis=36,352,630
[RTN] rtn/modelo > construcao concluida
[RTN] rtn/exp > experimento centralizado criado
[RTN] rtn/exp > dispositivo selecionado: cuda
[RTN] rtn/exp > gpu: NVIDIA H200 MIG 1g.18gb; CUDA=12.6
[RTN] rtn/exp > treinamento: epochs=2, lr=0.0026159960682001554, momentum=0.9185585731063599, weight_decay=0.0002902988766898052, warmup=300 passos + cosseno, grad_clip=5.0
[RTN] rtn/exp > avaliacao (protocolo da tese): IoU=0.1, limiar de score=0.5, NMS entre ladrilhos=0.3
[RTN] rtn/exp > checkpoint: /tmp/rtn_optuna_peye3ysr/trial_0.pt
[RTN] rtn/dados > montando o dataloader de treino: itens=1112, batch_size=4, shuffle=True, num_workers=0
[RTN] rtn/treino > inicio da epoca 1/2; lotes=278
[RTN] rtn/treino > scheduler: 556 passos, aquecimento=55, cosseno ate 2.62e-05
[RTN] rtn/treino > primeiro lote: tensor=(4, 3, 640, 640), caixas=[23, 26, 10, 23]
[RTN] rtn/modelo > primeiro forward: entrada=(3, 640, 640), modo=treino
/nfs/tmp/bernardozschaber/tbdataset2/input/RetinaExperiment.py:233: UserWarning: Converting a tensor with requires_grad=True to a scalar may lead to unexpected behavior.
Consider using tensor.detach() first. (Triggered internally at /__w/pytorch/pytorch/torch/csrc/autograd/generated/python_variable_methods.cpp:820.)
  detalhes = ", ".join(f"{k}={float(v):.4f}" for k, v in perdas.items())
[RTN] rtn/treino > epoca 1/2, lote 25/278: loss=1.9397 (classification=1.3275, bbox_regression=0.6122), lr=1.19e-03
[RTN] rtn/treino > epoca 1/2, lote 50/278: loss=1.5384 (classification=0.9429, bbox_regression=0.5956), lr=2.38e-03
[RTN] rtn/treino > epoca 1/2, lote 75/278: loss=1.2931 (classification=0.7310, bbox_regression=0.5621), lr=2.61e-03
[RTN] rtn/treino > epoca 1/2, lote 100/278: loss=1.0871 (classification=0.5293, bbox_regression=0.5578), lr=2.56e-03
[RTN] rtn/treino > epoca 1/2, lote 125/278: loss=1.0483 (classification=0.5060, bbox_regression=0.5423), lr=2.49e-03
[RTN] rtn/treino > epoca 1/2, lote 150/278: loss=9.4113 (classification=9.0159, bbox_regression=0.3954), lr=2.39e-03
[RTN] rtn/treino > epoca 1/2, lote 175/278: loss=1.0091 (classification=0.5122, bbox_regression=0.4969), lr=2.27e-03
[RTN] rtn/treino > epoca 1/2, lote 200/278: loss=0.8751 (classification=0.3718, bbox_regression=0.5033), lr=2.12e-03
[RTN] rtn/treino > epoca 1/2, lote 225/278: loss=0.8983 (classification=0.4286, bbox_regression=0.4697), lr=1.95e-03
[RTN] rtn/treino > epoca 1/2, lote 250/278: loss=0.9447 (classification=0.4500, bbox_regression=0.4947), lr=1.76e-03
[RTN] rtn/treino > epoca 1/2, lote 275/278: loss=0.8511 (classification=0.3823, bbox_regression=0.4689), lr=1.57e-03
[RTN] rtn/treino > fim da epoca 1/2: loss_medio=1.3009, LOSS_CLASSIFICATION=0.7703, LOSS_BBOX_REGRESSION=0.5306, BOXES=13928.0000, lotes=278/278 (nao finitos=0), lr=1.54e-03
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2649 MiB
[RTN] rtn/dados > montando o dataloader de treino: itens=1112, batch_size=4, shuffle=True, num_workers=0
[RTN] rtn/treino > inicio da epoca 2/2; lotes=278
[RTN] rtn/treino > epoca 2/2, lote 25/278: loss=0.7918 (classification=0.3322, bbox_regression=0.4596), lr=1.34e-03
[RTN] rtn/treino > epoca 2/2, lote 50/278: loss=0.8841 (classification=0.4257, bbox_regression=0.4584), lr=1.14e-03
[RTN] rtn/treino > epoca 2/2, lote 75/278: loss=0.7886 (classification=0.3414, bbox_regression=0.4472), lr=9.41e-04
[RTN] rtn/treino > epoca 2/2, lote 100/278: loss=0.8359 (classification=0.3902, bbox_regression=0.4457), lr=7.52e-04
[RTN] rtn/treino > epoca 2/2, lote 125/278: loss=0.6888 (classification=0.2624, bbox_regression=0.4264), lr=5.78e-04
[RTN] rtn/treino > epoca 2/2, lote 150/278: loss=0.8608 (classification=0.3938, bbox_regression=0.4671), lr=4.21e-04
[RTN] rtn/treino > epoca 2/2, lote 175/278: loss=0.8709 (classification=0.4027, bbox_regression=0.4682), lr=2.87e-04
[RTN] rtn/treino > epoca 2/2, lote 200/278: loss=0.8423 (classification=0.3642, bbox_regression=0.4781), lr=1.78e-04
[RTN] rtn/treino > epoca 2/2, lote 225/278: loss=0.7209 (classification=0.2905, bbox_regression=0.4304), lr=9.70e-05
[RTN] rtn/treino > epoca 2/2, lote 250/278: loss=0.7455 (classification=0.3213, bbox_regression=0.4242), lr=4.61e-05
[RTN] rtn/treino > epoca 2/2, lote 275/278: loss=0.8231 (classification=0.3564, bbox_regression=0.4667), lr=2.64e-05
[RTN] rtn/treino > fim da epoca 2/2: loss_medio=0.8339, LOSS_CLASSIFICATION=0.3941, LOSS_BBOX_REGRESSION=0.4398, BOXES=13724.0000, lotes=278/278 (nao finitos=0), lr=2.62e-05
[RTN] rtn/treino > memoria CUDA: alocada=449 MiB, pico=2652 MiB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=6, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=17, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=32, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=41, acertos(IoU 0.1)=28
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=24, acertos(IoU 0.1)=18
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=9, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=6, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=12, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=20, acertos(IoU 0.1)=20
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=35, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=33, acertos(IoU 0.1)=26
[RTN] rtn/optuna > trial 0 epoca 2/2: loss_treino=0.8339, F1=0.8265 (melhor 0.8265), F1@0.5=0.8265, AP_TESE=0.7969, AP_VOC=0.8855, limiar_val=0.50, 370s
[RTN] rtn/optuna > trial 0 FIM: estado=COMPLETE, F1=0.8265, 12.3 min, pico VRAM=2652 MiB; melhor ate agora: trial 0 = 0.8265
[RTN] OK: busca de hiperparametros (Optuna) | 737.9s
[RTN] rtn/optuna > busca encerrada: 1 trials, estados={'COMPLETE': 1}
[RTN] rtn/optuna > top 1: trial 0 F1=0.8265 {"learning_rate": 0.0026159960682001554, "momentum": 0.9185585731063599, "weight_decay": 0.0002902988766898052, "grad_clip": 5.0, "batch_size": 4, "focal_alpha": 0.5, "focal_gamma": 2.0, "fg_iou": 0.4, "nms_thresh": 0.4, "merge_nms": 0.3}
[RTN] rtn/optuna > importancia nao calculada: ValueError: Cannot evaluate parameter importances with only a single trial.
[RTN] rtn/optuna > melhor configuracao (trial 0): {"trainable_layers": 5, "warmup_steps": 300, "learning_rate": 0.0026159960682001554, "momentum": 0.9185585731063599, "weight_decay": 0.0002902988766898052, "grad_clip": 5.0, "batch_size": 4, "focal_alpha": 0.5, "focal_gamma": 2.0, "fg_iou": 0.4, "nms_thresh": 0.4, "merge_nms": 0.3}
[RTN] INICIO: construcao do modelo final (2 epocas)
[RTN] rtn/modelo > iniciando a construcao do retinanet R50-FPN v2
[RTN] rtn/modelo > backbone pre-treinado COCO: True
[RTN] INICIO: carregar o detector e o backbone ResNet-50
[RTN] OK: carregar o detector e o backbone ResNet-50 | 4.4s
[RTN] INICIO: ajustar ancoras e cabeca de classificacao
[RTN] OK: ajustar ancoras e cabeca de classificacao | 0.2s
[RTN] rtn/modelo > ancoras: ((16, 20, 25), (32, 40, 51), (64, 81, 102), (128, 161, 203), (256, 323, 406)); classes=2 (inclui o fundo); camadas treinaveis do backbone=5
[RTN] rtn/modelo > entrada fixa em 640x640; score_thresh=0.05, nms_thresh=0.4, detections_per_img=300
[RTN] rtn/modelo > parametros: total=36,352,630, treinaveis=36,352,630
[RTN] rtn/modelo > construcao concluida
[RTN] rtn/exp > experimento centralizado criado
[RTN] rtn/exp > dispositivo selecionado: cuda
[RTN] rtn/exp > gpu: NVIDIA H200 MIG 1g.18gb; CUDA=12.6
[RTN] rtn/exp > treinamento: epochs=2, lr=0.0026159960682001554, momentum=0.9185585731063599, weight_decay=0.0002902988766898052, warmup=300 passos + cosseno, grad_clip=5.0
[RTN] rtn/exp > avaliacao (protocolo da tese): IoU=0.1, limiar de score=0.5, NMS entre ladrilhos=0.3
[RTN] rtn/exp > checkpoint: /output/retinanet_bacilos.pt
[RTN] OK: construcao do modelo final (2 epocas) | 4.7s
[RTN] INICIO: treino final (Experiment.run)
[RTN] Starting Centralized Training
[RTN] Model training started
[RTN] rtn/dados > montando o dataloader de treino: itens=1112, batch_size=4, shuffle=True, num_workers=0
[RTN] rtn/treino > inicio da epoca 1/2; lotes=278
[RTN] rtn/treino > scheduler: 556 passos, aquecimento=55, cosseno ate 2.62e-05
[RTN] rtn/treino > primeiro lote: tensor=(4, 3, 640, 640), caixas=[23, 26, 10, 23]
[RTN] rtn/modelo > primeiro forward: entrada=(3, 640, 640), modo=treino
[RTN] rtn/treino > epoca 1/2, lote 25/278: loss=1.9397 (classification=1.3275, bbox_regression=0.6122), lr=1.19e-03
[RTN] rtn/treino > epoca 1/2, lote 50/278: loss=1.5384 (classification=0.9429, bbox_regression=0.5956), lr=2.38e-03
[RTN] rtn/treino > epoca 1/2, lote 75/278: loss=1.2931 (classification=0.7310, bbox_regression=0.5621), lr=2.61e-03
[RTN] rtn/treino > epoca 1/2, lote 100/278: loss=1.0871 (classification=0.5293, bbox_regression=0.5578), lr=2.56e-03
[RTN] rtn/treino > epoca 1/2, lote 125/278: loss=1.0483 (classification=0.5060, bbox_regression=0.5423), lr=2.49e-03
[RTN] rtn/treino > epoca 1/2, lote 150/278: loss=9.4113 (classification=9.0159, bbox_regression=0.3954), lr=2.39e-03
[RTN] rtn/treino > epoca 1/2, lote 175/278: loss=1.0091 (classification=0.5122, bbox_regression=0.4969), lr=2.27e-03
[RTN] rtn/treino > epoca 1/2, lote 200/278: loss=0.8751 (classification=0.3718, bbox_regression=0.5033), lr=2.12e-03
[RTN] rtn/treino > epoca 1/2, lote 225/278: loss=0.8983 (classification=0.4286, bbox_regression=0.4697), lr=1.95e-03
[RTN] rtn/treino > epoca 1/2, lote 250/278: loss=0.9447 (classification=0.4500, bbox_regression=0.4947), lr=1.76e-03
[RTN] rtn/treino > epoca 1/2, lote 275/278: loss=0.8511 (classification=0.3823, bbox_regression=0.4689), lr=1.57e-03
[RTN] rtn/treino > fim da epoca 1/2: loss_medio=1.3009, LOSS_CLASSIFICATION=0.7703, LOSS_BBOX_REGRESSION=0.5306, BOXES=13928.0000, lotes=278/278 (nao finitos=0), lr=1.54e-03
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2649 MiB
[RTN] [TRAIN] Epoch [1] Training Loss: 1.3009, Time: 313.14 seconds
[RTN] rtn/dados > montando o dataloader de validacao: itens=108, batch_size=4, shuffle=False, num_workers=0
[RTN] rtn/valid > inicio da validacao da epoca 1
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=28, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=21, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=17, acertos(IoU 0.1)=11
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=21, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=42, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=42, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=19, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=22, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=22, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=40, acertos(IoU 0.1)=22
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=54, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=7, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=27, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=9, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=41, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=34, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=17, acertos(IoU 0.1)=3
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=22, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=61, acertos(IoU 0.1)=30
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=48, acertos(IoU 0.1)=27
[RTN] rtn/valid > resultado da epoca 1: loss=2.8067, PRECISION=0.4512, RECALL=0.8758, F1=0.5956, AP_TESE=0.6867, AP_VOC=0.7544, AP50=0.4076, F1_IOU50=0.4333, THRESHOLD=0.5000, PREDICTIONS=594.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.7000, F1_BEST_THRESHOLD=0.7145
[RTN] INICIO: salvar o checkpoint em /output/retinanet_bacilos.pt
[RTN] OK: salvar o checkpoint em /output/retinanet_bacilos.pt | 0.4s
[RTN] rtn/ckpt > nova melhor AP (IoU 0.1) na validacao: -1.0000 -> 0.7544; limiar de score escolhido=0.70
[RTN] [TEST] Epoch [1] Test Loss: 2.8067, Time: 37.58 seconds
[RTN] rtn/dados > montando o dataloader de treino: itens=1112, batch_size=4, shuffle=True, num_workers=0
[RTN] rtn/treino > inicio da epoca 2/2; lotes=278
[RTN] rtn/treino > epoca 2/2, lote 25/278: loss=0.8483 (classification=0.3687, bbox_regression=0.4796), lr=1.34e-03
[RTN] rtn/treino > epoca 2/2, lote 50/278: loss=0.8490 (classification=0.5034, bbox_regression=0.3455), lr=1.14e-03
[RTN] rtn/treino > epoca 2/2, lote 75/278: loss=0.8638 (classification=0.3984, bbox_regression=0.4654), lr=9.41e-04
[RTN] rtn/treino > epoca 2/2, lote 100/278: loss=0.9139 (classification=0.4635, bbox_regression=0.4504), lr=7.52e-04
[RTN] rtn/treino > epoca 2/2, lote 125/278: loss=0.8748 (classification=0.4960, bbox_regression=0.3787), lr=5.78e-04
[RTN] rtn/treino > epoca 2/2, lote 150/278: loss=0.8823 (classification=0.4282, bbox_regression=0.4541), lr=4.21e-04
[RTN] rtn/treino > epoca 2/2, lote 175/278: loss=0.7524 (classification=0.3080, bbox_regression=0.4444), lr=2.87e-04
[RTN] rtn/treino > epoca 2/2, lote 200/278: loss=0.7755 (classification=0.3666, bbox_regression=0.4090), lr=1.78e-04
[RTN] rtn/treino > epoca 2/2, lote 225/278: loss=0.7214 (classification=0.2813, bbox_regression=0.4401), lr=9.70e-05
[RTN] rtn/treino > epoca 2/2, lote 250/278: loss=0.7377 (classification=0.3043, bbox_regression=0.4334), lr=4.61e-05
[RTN] rtn/treino > epoca 2/2, lote 275/278: loss=0.7853 (classification=0.3530, bbox_regression=0.4323), lr=2.64e-05
[RTN] rtn/treino > fim da epoca 2/2: loss_medio=0.8713, LOSS_CLASSIFICATION=0.4320, LOSS_BBOX_REGRESSION=0.4393, BOXES=13819.0000, lotes=278/278 (nao finitos=0), lr=2.62e-05
[RTN] rtn/treino > memoria CUDA: alocada=448 MiB, pico=2649 MiB
[RTN] [TRAIN] Epoch [2] Training Loss: 0.8713, Time: 314.60 seconds
[RTN] rtn/dados > montando o dataloader de validacao: itens=108, batch_size=4, shuffle=False, num_workers=0
[RTN] rtn/valid > inicio da validacao da epoca 2
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=8, acertos(IoU 0.1)=8
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=8, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=19, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=15, acertos(IoU 0.1)=10
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=8, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=25, acertos(IoU 0.1)=18
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=27, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=2, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=11, acertos(IoU 0.1)=8
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=18, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=3
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=38, acertos(IoU 0.1)=30
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=28, acertos(IoU 0.1)=22
[RTN] rtn/valid > resultado da epoca 2: loss=1.1471, PRECISION=0.7756, RECALL=0.7908, F1=0.7832, AP_TESE=0.7230, AP_VOC=0.8404, AP50=0.4782, F1_IOU50=0.5955, THRESHOLD=0.5000, PREDICTIONS=312.0000, GROUND_TRUTH=306.0000, BEST_THRESHOLD=0.5500, F1_BEST_THRESHOLD=0.7868
[RTN] INICIO: salvar o checkpoint em /output/retinanet_bacilos.pt
[RTN] OK: salvar o checkpoint em /output/retinanet_bacilos.pt | 0.4s
[RTN] rtn/ckpt > nova melhor AP (IoU 0.1) na validacao: 0.7544 -> 0.8404; limiar de score escolhido=0.55
[RTN] [TEST] Epoch [2] Test Loss: 1.1471, Time: 36.83 seconds
[RTN] Model training finished
[RTN] Model weights successfully copied - /output/model_final.pt
[RTN] Finishing Centralized Training
[RTN] OK: treino final (Experiment.run) | 702.5s
[RTN] rtn/teste > iniciando a avaliacao final do conjunto de teste
[RTN] INICIO: carregar o melhor modelo (/output/retinanet_bacilos.pt)
[RTN] rtn/ckpt > checkpoint da epoca 2 com limiar de score 0.55
[RTN] OK: carregar o melhor modelo (/output/retinanet_bacilos.pt) | 0.1s
[RTN] rtn/aval > teste 1/40: arquivo=S3F8.jpg, anotadas=36, predicoes>=0.5=35, acertos(IoU 0.1)=24
[RTN] rtn/aval > teste 2/40: arquivo=S7F13.jpg, anotadas=17, predicoes>=0.5=24, acertos(IoU 0.1)=16
[RTN] rtn/aval > teste 3/40: arquivo=S1F24.jpg, anotadas=5, predicoes>=0.5=5, acertos(IoU 0.1)=5
[RTN] rtn/aval > teste 4/40: arquivo=S7F20.jpg, anotadas=26, predicoes>=0.5=35, acertos(IoU 0.1)=26
[RTN] rtn/aval > teste 5/40: arquivo=S1F16.jpg, anotadas=10, predicoes>=0.5=14, acertos(IoU 0.1)=10
[RTN] rtn/aval > teste 6/40: arquivo=S3F11.jpg, anotadas=44, predicoes>=0.5=18, acertos(IoU 0.1)=11
[RTN] rtn/aval > teste 7/40: arquivo=S5F11.jpg, anotadas=22, predicoes>=0.5=25, acertos(IoU 0.1)=17
[RTN] rtn/aval > teste 8/40: arquivo=S6F14.jpg, anotadas=1, predicoes>=0.5=2, acertos(IoU 0.1)=1
[RTN] rtn/aval > teste 9/40: arquivo=S2F7.jpg, anotadas=30, predicoes>=0.5=31, acertos(IoU 0.1)=28
[RTN] rtn/aval > teste 10/40: arquivo=S1F17.jpg, anotadas=18, predicoes>=0.5=19, acertos(IoU 0.1)=16
[RTN] rtn/aval > teste 11/40: arquivo=S2F20.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > teste 12/40: arquivo=S8F10.jpg, anotadas=8, predicoes>=0.5=9, acertos(IoU 0.1)=8
[RTN] rtn/aval > teste 13/40: arquivo=S2F10.jpg, anotadas=23, predicoes>=0.5=28, acertos(IoU 0.1)=21
[RTN] rtn/aval > teste 14/40: arquivo=S2F6.jpg, anotadas=16, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] rtn/aval > teste 15/40: arquivo=S3F9.jpg, anotadas=44, predicoes>=0.5=44, acertos(IoU 0.1)=38
[RTN] rtn/aval > teste 16/40: arquivo=S2F11.jpg, anotadas=10, predicoes>=0.5=12, acertos(IoU 0.1)=10
[RTN] rtn/aval > teste 17/40: arquivo=S4F3.jpg, anotadas=11, predicoes>=0.5=11, acertos(IoU 0.1)=10
[RTN] rtn/aval > teste 18/40: arquivo=S2F25.jpg, anotadas=17, predicoes>=0.5=17, acertos(IoU 0.1)=16
[RTN] rtn/aval > teste 19/40: arquivo=S1F7.jpg, anotadas=13, predicoes>=0.5=11, acertos(IoU 0.1)=10
[RTN] rtn/aval > teste 20/40: arquivo=S5F4.jpg, anotadas=5, predicoes>=0.5=7, acertos(IoU 0.1)=5
[RTN] rtn/aval > teste 21/40: arquivo=S8F2.jpg, anotadas=7, predicoes>=0.5=12, acertos(IoU 0.1)=7
[RTN] rtn/aval > teste 22/40: arquivo=S6F16.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > teste 23/40: arquivo=S8F9.jpg, anotadas=3, predicoes>=0.5=4, acertos(IoU 0.1)=3
[RTN] rtn/aval > teste 24/40: arquivo=S2F17.jpg, anotadas=11, predicoes>=0.5=13, acertos(IoU 0.1)=11
[RTN] rtn/aval > teste 25/40: arquivo=S5F12.jpg, anotadas=7, predicoes>=0.5=8, acertos(IoU 0.1)=6
[RTN] rtn/aval > teste 26/40: arquivo=S1F23.jpg, anotadas=13, predicoes>=0.5=13, acertos(IoU 0.1)=13
[RTN] rtn/aval > teste 27/40: arquivo=S1F20.jpg, anotadas=9, predicoes>=0.5=8, acertos(IoU 0.1)=8
[RTN] rtn/aval > teste 28/40: arquivo=S7F15.jpg, anotadas=10, predicoes>=0.5=13, acertos(IoU 0.1)=10
[RTN] rtn/aval > teste 29/40: arquivo=S3F15.jpg, anotadas=34, predicoes>=0.5=25, acertos(IoU 0.1)=22
[RTN] rtn/aval > teste 30/40: arquivo=S2F23.jpg, anotadas=22, predicoes>=0.5=25, acertos(IoU 0.1)=22
[RTN] rtn/aval > teste 31/40: arquivo=S5F15.jpg, anotadas=8, predicoes>=0.5=11, acertos(IoU 0.1)=7
[RTN] rtn/aval > teste 32/40: arquivo=S6F17.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > teste 33/40: arquivo=S8F8.jpg, anotadas=2, predicoes>=0.5=2, acertos(IoU 0.1)=2
[RTN] rtn/aval > teste 34/40: arquivo=S1F15.jpg, anotadas=15, predicoes>=0.5=15, acertos(IoU 0.1)=15
[RTN] rtn/aval > teste 35/40: arquivo=S6F18.jpg, anotadas=2, predicoes>=0.5=5, acertos(IoU 0.1)=2
[RTN] rtn/aval > teste 36/40: arquivo=S8F21.jpg, anotadas=26, predicoes>=0.5=29, acertos(IoU 0.1)=23
[RTN] rtn/aval > teste 37/40: arquivo=S2F12.jpg, anotadas=25, predicoes>=0.5=22, acertos(IoU 0.1)=20
[RTN] rtn/aval > teste 38/40: arquivo=S4F24.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=14
[RTN] rtn/aval > teste 39/40: arquivo=S8F20.jpg, anotadas=28, predicoes>=0.5=33, acertos(IoU 0.1)=26
[RTN] rtn/aval > teste 40/40: arquivo=S6F13.jpg, anotadas=6, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/teste > limiar 0.50 (tese): PRECISION=0.8111, RECALL=0.8322, F1=0.8215, AP_TESE=0.7737, AP_VOC=0.8798, AP50=0.4826, F1_IOU50=0.5884, THRESHOLD=0.5000, PREDICTIONS=630.0000, GROUND_TRUTH=614.0000
[RTN] rtn/teste > limiar 0.55 (escolhido na validacao): PRECISION=0.8736, RECALL=0.7655, F1=0.8160, AP_TESE=0.7196, AP_VOC=0.8798, AP50=0.4826, F1_IOU50=0.5903, THRESHOLD=0.5500, PREDICTIONS=538.0000, GROUND_TRUTH=614.0000
[RTN] rtn/teste > alvo da tese (Exp. 8.1, Faster R-CNN + particao): PRECISION=0.8769, RECALL=0.9341, F1=0.9046, AP=0.8664
[RTN] rtn/teste > metricas finais: {'PRECISION': 0.8111111111111111, 'RECALL': 0.8322475570032574, 'F1': 0.8215434083601286, 'AP_TESE': 0.7737187140198674, 'AP_VOC': 0.8797575053321833, 'AP50': 0.4826428484514967, 'F1_IOU50': 0.5884244372990355, 'THRESHOLD': 0.5, 'PREDICTIONS': 630.0, 'GROUND_TRUTH': 614.0, 'PRECISION_VAL_THRESHOLD': 0.8736059479553904, 'RECALL_VAL_THRESHOLD': 0.7654723127035831, 'F1_VAL_THRESHOLD': 0.8159722222222222, 'AP_TESE_VAL_THRESHOLD': 0.7195565714212426, 'VAL_THRESHOLD': 0.55}
[RTN] rtn/run > metricas no conjunto de teste: {'PRECISION': 0.8111111111111111, 'RECALL': 0.8322475570032574, 'F1': 0.8215434083601286, 'AP_TESE': 0.7737187140198674, 'AP_VOC': 0.8797575053321833, 'AP50': 0.4826428484514967, 'F1_IOU50': 0.5884244372990355, 'THRESHOLD': 0.5, 'PREDICTIONS': 630.0, 'GROUND_TRUTH': 614.0, 'PRECISION_VAL_THRESHOLD': 0.8736059479553904, 'RECALL_VAL_THRESHOLD': 0.7654723127035831, 'F1_VAL_THRESHOLD': 0.8159722222222222, 'AP_TESE_VAL_THRESHOLD': 0.7195565714212426, 'VAL_THRESHOLD': 0.55}
[RTN] rtn/teste > referencia RetinaNet da tese (Thales, dataset-2/3): P=0.9078/0.9285, R=0.5002/0.5314, F1=0.6447/0.6748, AP=0.4707/0.5040
[RTN] rtn/run > execucao finalizada
[volcanopy] Job finished.
