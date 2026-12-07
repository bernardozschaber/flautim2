━━━ Pod: kvol-tbdataset3-main-0 ━━━
[volcanopy] /output   -> /nfs/tmp/bernardozschaber/tbdataset3/output
[volcanopy] /workspace -> /nfs/tmp/bernardozschaber/tbdataset3/input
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
   ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 2.0/2.0 MB 20.7 MB/s eta 0:00:00
Downloading setuptools-84.2.1-py3-none-any.whl (876 kB)
   ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 876.3/876.3 kB 33.6 MB/s eta 0:00:00
Downloading wheel-0.48.0-py3-none-any.whl (33 kB)
Downloading packaging-26.4-py3-none-any.whl (140 kB)
   ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 140.0/140.0 kB 65.1 MB/s eta 0:00:00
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
     ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 706.8/706.8 MB 20.4 MB/s  0:00:28
Collecting nvidia-cusparselt-cu12==0.7.1 (from torch==2.14.1+cu126->-r requirements.txt (line 4))
  Downloading nvidia_cusparselt_cu12-0.7.1-py3-none-manylinux2014_x86_64.whl (287.2 MB)
     ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 287.2/287.2 MB 26.5 MB/s  0:00:10
Collecting nvidia-nccl-cu12==2.29.3 (from torch==2.14.1+cu126->-r requirements.txt (line 4))
  Downloading nvidia_nccl_cu12-2.29.3-py3-none-manylinux_2_18_x86_64.whl (289.8 MB)
     ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 289.8/289.8 MB 21.0 MB/s  0:00:13
Collecting nvidia-nvshmem-cu12==3.4.5 (from torch==2.14.1+cu126->-r requirements.txt (line 4))
  Downloading nvidia_nvshmem_cu12-3.4.5-py3-none-manylinux2014_x86_64.manylinux_2_17_x86_64.whl (139.1 MB)
     ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 139.1/139.1 MB 27.3 MB/s  0:00:05
Collecting nvidia-nvjitlink-cu12<13,>=12.6.85 (from torch==2.14.1+cu126->-r requirements.txt (line 4))
  Downloading nvidia_nvjitlink_cu12-12.9.86-py3-none-manylinux2010_x86_64.manylinux_2_12_x86_64.whl (39.7 MB)
     ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 39.7/39.7 MB 29.6 MB/s  0:00:01
Collecting triton~=3.8.0 (from torch==2.14.1+cu126->-r requirements.txt (line 4))
  Downloading triton-3.8.0-cp311-cp311-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl.metadata (978 bytes)
Collecting pillow!=8.3.*,>=5.3.0 (from torchvision==0.29.1+cu126->-r requirements.txt (line 5))
  Downloading pillow-13.0.0-cp311-cp311-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl.metadata (9.1 kB)
Collecting nvidia-cublas-cu12==12.6.4.1.* (from cuda-toolkit[cublas,cudart,cufft,cufile,cupti,curand,cusolver,cusparse,nvrtc,nvtx]==12.6.3; platform_system == "Linux"->torch==2.14.1+cu126->-r requirements.txt (line 4))
  Downloading nvidia_cublas_cu12-12.6.4.1-py3-none-manylinux2014_x86_64.manylinux_2_17_x86_64.whl (393.1 MB)
     ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 393.1/393.1 MB 27.9 MB/s  0:00:13
Collecting nvidia-cuda-runtime-cu12==12.6.77.* (from cuda-toolkit[cublas,cudart,cufft,cufile,cupti,curand,cusolver,cusparse,nvrtc,nvtx]==12.6.3; platform_system == "Linux"->torch==2.14.1+cu126->-r requirements.txt (line 4))
  Downloading nvidia_cuda_runtime_cu12-12.6.77-py3-none-manylinux2014_x86_64.manylinux_2_17_x86_64.whl (897 kB)
     ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 897.7/897.7 kB 12.8 MB/s  0:00:00
Collecting nvidia-cufft-cu12==11.3.0.4.* (from cuda-toolkit[cublas,cudart,cufft,cufile,cupti,curand,cusolver,cusparse,nvrtc,nvtx]==12.6.3; platform_system == "Linux"->torch==2.14.1+cu126->-r requirements.txt (line 4))
  Downloading nvidia_cufft_cu12-11.3.0.4-py3-none-manylinux2014_x86_64.manylinux_2_17_x86_64.whl (200.2 MB)
     ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 200.2/200.2 MB 19.2 MB/s  0:00:10
Collecting nvidia-cufile-cu12==1.11.1.6.* (from cuda-toolkit[cublas,cudart,cufft,cufile,cupti,curand,cusolver,cusparse,nvrtc,nvtx]==12.6.3; platform_system == "Linux"->torch==2.14.1+cu126->-r requirements.txt (line 4))
  Downloading nvidia_cufile_cu12-1.11.1.6-py3-none-manylinux2014_x86_64.manylinux_2_17_x86_64.whl (1.1 MB)
     ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 1.1/1.1 MB 24.1 MB/s  0:00:00
Collecting nvidia-cuda-cupti-cu12==12.6.80.* (from cuda-toolkit[cublas,cudart,cufft,cufile,cupti,curand,cusolver,cusparse,nvrtc,nvtx]==12.6.3; platform_system == "Linux"->torch==2.14.1+cu126->-r requirements.txt (line 4))
  Downloading nvidia_cuda_cupti_cu12-12.6.80-py3-none-manylinux2014_x86_64.manylinux_2_17_x86_64.whl (8.9 MB)
     ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 8.9/8.9 MB 26.2 MB/s  0:00:00
Collecting nvidia-curand-cu12==10.3.7.77.* (from cuda-toolkit[cublas,cudart,cufft,cufile,cupti,curand,cusolver,cusparse,nvrtc,nvtx]==12.6.3; platform_system == "Linux"->torch==2.14.1+cu126->-r requirements.txt (line 4))
  Downloading nvidia_curand_cu12-10.3.7.77-py3-none-manylinux2014_x86_64.manylinux_2_17_x86_64.whl (56.3 MB)
     ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 56.3/56.3 MB 29.2 MB/s  0:00:01
Collecting nvidia-cusolver-cu12==11.7.1.2.* (from cuda-toolkit[cublas,cudart,cufft,cufile,cupti,curand,cusolver,cusparse,nvrtc,nvtx]==12.6.3; platform_system == "Linux"->torch==2.14.1+cu126->-r requirements.txt (line 4))
  Downloading nvidia_cusolver_cu12-11.7.1.2-py3-none-manylinux2014_x86_64.manylinux_2_17_x86_64.whl (158.2 MB)
     ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 158.2/158.2 MB 25.6 MB/s  0:00:06
Collecting nvidia-cusparse-cu12==12.5.4.2.* (from cuda-toolkit[cublas,cudart,cufft,cufile,cupti,curand,cusolver,cusparse,nvrtc,nvtx]==12.6.3; platform_system == "Linux"->torch==2.14.1+cu126->-r requirements.txt (line 4))
  Downloading nvidia_cusparse_cu12-12.5.4.2-py3-none-manylinux2014_x86_64.manylinux_2_17_x86_64.whl (216.6 MB)
     ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 216.6/216.6 MB 27.0 MB/s  0:00:08
Collecting nvidia-cuda-nvrtc-cu12==12.6.85.* (from cuda-toolkit[cublas,cudart,cufft,cufile,cupti,curand,cusolver,cusparse,nvrtc,nvtx]==12.6.3; platform_system == "Linux"->torch==2.14.1+cu126->-r requirements.txt (line 4))
  Downloading nvidia_cuda_nvrtc_cu12-12.6.85-py3-none-manylinux2010_x86_64.manylinux_2_12_x86_64.whl (23.6 MB)
     ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 23.6/23.6 MB 31.0 MB/s  0:00:00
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
   ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 869.1/869.1 MB 26.1 MB/s  0:00:28
Downloading torchvision-0.29.1%2Bcu126-cp311-cp311-manylinux_2_28_x86_64.whl (7.2 MB)
   ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 7.2/7.2 MB 27.9 MB/s  0:00:00
Downloading optuna-4.9.0-py3-none-any.whl (425 kB)
Downloading cuda_bindings-12.9.11-cp311-cp311-manylinux_2_24_x86_64.manylinux_2_28_x86_64.whl (6.0 MB)
   ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 6.0/6.0 MB 30.6 MB/s  0:00:00
Downloading cuda_pathfinder-1.9.1-py3-none-any.whl (63 kB)
Downloading triton-3.8.0-cp311-cp311-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl (246.8 MB)
   ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 246.8/246.8 MB 28.9 MB/s  0:00:08
Downloading numpy-2.4.6-cp311-cp311-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl (16.9 MB)
   ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 16.9/16.9 MB 43.0 MB/s  0:00:00
Downloading pandas-3.1.2-cp311-cp311-manylinux_2_24_x86_64.manylinux_2_28_x86_64.whl (12.4 MB)
   ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 12.4/12.4 MB 29.8 MB/s  0:00:00
Downloading opencv_python_headless-5.1.0.95-cp37-abi3-manylinux_2_28_x86_64.whl (63.7 MB)
   ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 63.7/63.7 MB 31.7 MB/s  0:00:02
Downloading scikit_learn-1.9.1-cp311-cp311-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl (9.3 MB)
   ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 9.3/9.3 MB 32.2 MB/s  0:00:00
Downloading alembic-1.20.1-py3-none-any.whl (270 kB)
Downloading fsspec-2026.9.0-py3-none-any.whl (221 kB)
Downloading joblib-1.6.0-py3-none-any.whl (306 kB)
Downloading cloudpickle-3.1.3-py3-none-any.whl (22 kB)
Downloading narwhals-2.30.0-py3-none-any.whl (510 kB)
Downloading networkx-3.6.1-py3-none-any.whl (2.1 MB)
   ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 2.1/2.1 MB 31.9 MB/s  0:00:00
Downloading pillow-13.0.0-cp311-cp311-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl (7.1 MB)
   ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 7.1/7.1 MB 30.5 MB/s  0:00:00
Downloading python_dateutil-4.0.0-py3-none-any.whl (92 kB)
Downloading scipy-1.17.1-cp311-cp311-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl (35.3 MB)
   ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 35.3/35.3 MB 25.2 MB/s  0:00:01
Downloading sqlalchemy-2.1.10-cp311-cp311-manylinux2014_x86_64.manylinux_2_17_x86_64.manylinux_2_28_x86_64.whl (4.7 MB)
   ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 4.7/4.7 MB 29.5 MB/s  0:00:00
Downloading sympy-1.14.0-py3-none-any.whl (6.3 MB)
   ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 6.3/6.3 MB 32.7 MB/s  0:00:00
Downloading mpmath-1.3.0-py3-none-any.whl (536 kB)
   ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 536.2/536.2 kB 23.6 MB/s  0:00:00
Downloading threadpoolctl-3.8.0-py3-none-any.whl (32 kB)
Downloading typing_extensions-4.16.0-py3-none-any.whl (45 kB)
Downloading colorlog-6.12.0-py3-none-any.whl (12 kB)
Downloading filelock-4.3.3-py3-none-any.whl (245 kB)
Downloading jinja2-3.1.6-py3-none-any.whl (134 kB)
Downloading markupsafe-3.0.4-cp311-cp311-manylinux2014_x86_64.manylinux_2_17_x86_64.manylinux_2_28_x86_64.whl (22 kB)
Downloading mako-1.4.3-py3-none-any.whl (80 kB)
Downloading pyyaml-6.0.4-cp311-cp311-manylinux2014_x86_64.manylinux_2_17_x86_64.manylinux_2_28_x86_64.whl (828 kB)
   ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━ 828.0/828.0 kB 29.1 MB/s  0:00:00
Downloading tqdm-4.70.1-py3-none-any.whl (80 kB)
Downloading tzdata-2026.6-py2.py3-none-any.whl (348 kB)
Installing collected packages: nvidia-cusparselt-cu12, mpmath, cuda-toolkit, tzdata, typing-extensions, triton, tqdm, threadpoolctl, sympy, PyYAML, pillow, nvidia-nvtx-cu12, nvidia-nvshmem-cu12, nvidia-nvjitlink-cu12, nvidia-nccl-cu12, nvidia-curand-cu12, nvidia-cufile-cu12, nvidia-cuda-runtime-cu12, nvidia-cuda-nvrtc-cu12, nvidia-cuda-cupti-cu12, nvidia-cublas-cu12, numpy, networkx, narwhals, MarkupSafe, fsspec, filelock, cuda-pathfinder, colorlog, cloudpickle, sqlalchemy, scipy, python-dateutil, opencv-python-headless, nvidia-cusparse-cu12, nvidia-cufft-cu12, nvidia-cudnn-cu12, Mako, joblib, jinja2, cuda-bindings, scikit-learn, pandas, nvidia-cusolver-cu12, alembic, optuna, torch, torchvision

Successfully installed Mako-1.4.3 MarkupSafe-3.0.4 PyYAML-6.0.4 alembic-1.20.1 cloudpickle-3.1.3 colorlog-6.12.0 cuda-bindings-12.9.11 cuda-pathfinder-1.9.1 cuda-toolkit-12.6.3 filelock-4.3.3 fsspec-2026.9.0 jinja2-3.1.6 joblib-1.6.0 mpmath-1.3.0 narwhals-2.30.0 networkx-3.6.1 numpy-2.4.6 nvidia-cublas-cu12-12.6.4.1 nvidia-cuda-cupti-cu12-12.6.80 nvidia-cuda-nvrtc-cu12-12.6.85 nvidia-cuda-runtime-cu12-12.6.77 nvidia-cudnn-cu12-9.10.2.21 nvidia-cufft-cu12-11.3.0.4 nvidia-cufile-cu12-1.11.1.6 nvidia-curand-cu12-10.3.7.77 nvidia-cusolver-cu12-11.7.1.2 nvidia-cusparse-cu12-12.5.4.2 nvidia-cusparselt-cu12-0.7.1 nvidia-nccl-cu12-2.29.3 nvidia-nvjitlink-cu12-12.9.86 nvidia-nvshmem-cu12-3.4.5 nvidia-nvtx-cu12-12.6.77 opencv-python-headless-5.1.0.95 optuna-4.9.0 pandas-3.1.2 pillow-13.0.0 python-dateutil-4.0.0 scikit-learn-1.9.1 scipy-1.17.1 sqlalchemy-2.1.10 sympy-1.14.0 threadpoolctl-3.8.0 torch-2.14.1+cu126 torchvision-0.29.1+cu126 tqdm-4.70.1 triton-3.8.0 typing-extensions-4.16.0 tzdata-2026.6
[volcanopy] Running custom command...
[volcanopy] stdout/stderr também sendo gravado em /output/output.txt
[RTN] rtn/run > experimento de hiperparametros: retinanet-optunaFocalF1-flautim2
[RTN] rtn/run > ambiente | python=3.11.18 torch=2.14.1+cu126 cuda=True cwd=/nfs/tmp/bernardozschaber/tbdataset3/input codigo=/nfs/tmp/bernardozschaber/tbdataset3/input output=/output
[RTN] rtn/run > gpu: NVIDIA H200; VRAM livre=139.3/139.8 GiB
[RTN] rtn/run > arquivos na pasta do codigo: ['.DS_Store', '.ready', 'Dataset', 'RetinaDataset.py', 'RetinaExperiment.py', 'RetinaModel.py', '__pycache__', 'fl_common.py', 'main.py', 'requirements.txt']
[RTN] rtn/run > variaveis RETINA_*: {'RETINA_OPTUNA_TIMEOUT_HOURS': '24'}
[RTN] INICIO: importar o optuna
[RTN] rtn/optuna > versao 4.9.0
[RTN] OK: importar o optuna | 0.2s
[RTN] rtn/run > pasta do dataset: /nfs/tmp/bernardozschaber/tbdataset3/input/Dataset | conteudo=['Annotation.csv', 'images', 'view.py']; imagens .jpg em images/=500
[RTN] INICIO: construcao do Dataset
[RTN] rtn/dados > inicializando o dataset de bacilos
[RTN] rtn/dados > configuracao: tile_size=640, tile_overlap=128, crops_por_imagem=8, batch_size=4, num_workers=0, shuffle=True, semente=42, max_images=todas
[RTN] INICIO: localizar o dataset no disco
[RTN] rtn/dados > procurando o dataset a partir de: /nfs/tmp/bernardozschaber/tbdataset3/input/Dataset
[RTN] rtn/dados >   diretorio existe: /nfs | 2 item(ns): .migracao, tmp
[RTN] rtn/dados >   diretorio existe: /nfs/tmp | 38 item(ns): abraao-couto, allana-tavares, ana-teste, arthur-faria, beatriz@fl, bernardoloeseramaral, bernardozschaber, beto-teste ...
[RTN] rtn/dados >   diretorio existe: /nfs/tmp/bernardozschaber | 39 item(ns): .keep, 1111111, 1again, 22222222, 2again, 333333333, 3again, 4444444 ...
[RTN] rtn/dados >   diretorio existe: /nfs/tmp/bernardozschaber/tbdataset3 | 2 item(ns): input, output
[RTN] rtn/dados >   diretorio existe: /nfs/tmp/bernardozschaber/tbdataset3/input | 10 item(ns): .DS_Store, .ready, Dataset, RetinaDataset.py, RetinaExperiment.py, RetinaModel.py, __pycache__, fl_common.py ...
[RTN] rtn/dados >   diretorio existe: /nfs/tmp/bernardozschaber/tbdataset3/input/Dataset | 3 item(ns): Annotation.csv, images, view.py
[RTN] rtn/dados > caminho do dataset encontrado | annotation=/nfs/tmp/bernardozschaber/tbdataset3/input/Dataset/Annotation.csv images=/nfs/tmp/bernardozschaber/tbdataset3/input/Dataset/images
[RTN] OK: localizar o dataset no disco | 0.0s
[RTN] INICIO: indexar as imagens recursivamente
[RTN] rtn/dados > arquivos indexados: 500; nomes repetidos ignorados=0
[RTN] OK: indexar as imagens recursivamente | 0.1s
[RTN] INICIO: ler o Annotation.csv
[RTN] rtn/dados > lendo anotacoes em /nfs/tmp/bernardozschaber/tbdataset3/input/Dataset/Annotation.csv (113694 bytes)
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
[RTN] OK: validar e carregar as imagens anotadas | 4.2s
[RTN] INICIO: montar os splits treino/validacao/teste
[RTN] rtn/dados > cruzamento anotacoes x imagens: encontradas=199, ausentes=1
[RTN] rtn/dados > split sem sobreposicao: treino=139, validacao=20, teste=40, semente=42, limite=todas
[RTN] rtn/dados > particoes pytorch criadas: treino=139 imagens (1112 recortes/epoca), validacao=20 imagens (108 ladrilhos), teste=40 imagens (208 ladrilhos)
[RTN] OK: montar os splits treino/validacao/teste | 0.1s
[RTN] OK: construcao do Dataset | 4.3s
[RTN] rtn/optuna > busca: 20 trials x 12 epocas (validacao a cada 2), timeout=24.0h, objetivo=F1 na validacao, resultados em /output/optuna
/tmp/venv/lib/python3.11/site-packages/optuna/_experimental.py:33: ExperimentalWarning: Argument ``multivariate`` is an experimental feature. The interface can change in the future.
  optuna_warn(
[RTN] INICIO: busca de hiperparametros (Optuna)
[RTN] rtn/optuna > trial 0 INICIO: {"trainable_layers": 5, "warmup_steps": 300, "learning_rate": 0.0026159960682001554, "momentum": 0.9185585731063599, "weight_decay": 0.0002902988766898052, "grad_clip": 5.0, "batch_size": 4, "focal_alpha": 0.5, "focal_gamma": 2.0, "fg_iou": 0.4, "nms_thresh": 0.4, "merge_nms": 0.3}
[RTN] rtn/modelo > iniciando a construcao do retinanet R50-FPN v2
[RTN] rtn/modelo > backbone pre-treinado COCO: True
[RTN] INICIO: carregar o detector e o backbone ResNet-50
Downloading: "https://download.pytorch.org/models/retinanet_resnet50_fpn_v2_coco-5905b1c5.pth" to /root/.cache/torch/hub/checkpoints/retinanet_resnet50_fpn_v2_coco-5905b1c5.pth

  0%|          | 0.00/146M [00:00<?, ?B/s]
  1%|▏         | 2.00M/146M [00:00<00:07, 20.3MB/s]
  4%|▎         | 5.25M/146M [00:00<00:05, 27.8MB/s]
  6%|▌         | 8.50M/146M [00:00<00:04, 30.5MB/s]
  8%|▊         | 11.8M/146M [00:00<00:04, 31.6MB/s]
 10%|█         | 15.0M/146M [00:00<00:04, 32.4MB/s]
 12%|█▏        | 18.2M/146M [00:00<00:04, 32.9MB/s]
 15%|█▍        | 21.5M/146M [00:00<00:03, 33.0MB/s]
 17%|█▋        | 24.8M/146M [00:00<00:03, 33.1MB/s]
 19%|█▉        | 28.0M/146M [00:00<00:03, 33.3MB/s]
 21%|██▏       | 31.4M/146M [00:01<00:03, 33.6MB/s]
 24%|██▍       | 34.8M/146M [00:01<00:03, 34.1MB/s]
 26%|██▌       | 38.1M/146M [00:01<00:03, 33.9MB/s]
 28%|██▊       | 41.5M/146M [00:01<00:03, 33.9MB/s]
 31%|███       | 44.9M/146M [00:01<00:03, 34.1MB/s]
 33%|███▎      | 48.2M/146M [00:01<00:03, 34.1MB/s]
 35%|███▌      | 51.6M/146M [00:01<00:02, 34.2MB/s]
 38%|███▊      | 55.0M/146M [00:01<00:02, 34.1MB/s]
 40%|███▉      | 58.4M/146M [00:01<00:02, 33.9MB/s]
 42%|████▏     | 61.6M/146M [00:01<00:02, 33.5MB/s]
 44%|████▍     | 64.9M/146M [00:02<00:02, 33.1MB/s]
 47%|████▋     | 68.1M/146M [00:02<00:02, 32.9MB/s]
 49%|████▉     | 71.4M/146M [00:02<00:02, 33.0MB/s]
 51%|█████     | 74.6M/146M [00:02<00:02, 33.2MB/s]
 53%|█████▎    | 77.9M/146M [00:02<00:02, 33.3MB/s]
 56%|█████▌    | 81.1M/146M [00:02<00:02, 33.4MB/s]
 58%|█████▊    | 84.4M/146M [00:02<00:01, 33.4MB/s]
 60%|██████    | 87.6M/146M [00:02<00:01, 33.6MB/s]
 62%|██████▏   | 90.9M/146M [00:02<00:01, 33.6MB/s]
 65%|██████▍   | 94.5M/146M [00:02<00:01, 34.7MB/s]
 67%|██████▋   | 97.9M/146M [00:03<00:01, 34.3MB/s]
 69%|██████▉   | 101M/146M [00:03<00:01, 33.9MB/s] 
 72%|███████▏  | 104M/146M [00:03<00:01, 33.9MB/s]
 74%|███████▍  | 108M/146M [00:03<00:01, 35.0MB/s]
 77%|███████▋  | 112M/146M [00:03<00:00, 37.8MB/s]
 79%|███████▉  | 116M/146M [00:03<00:00, 37.6MB/s]
 82%|████████▏ | 120M/146M [00:03<00:00, 39.6MB/s]
 85%|████████▌ | 124M/146M [00:03<00:00, 40.6MB/s]
 88%|████████▊ | 128M/146M [00:03<00:00, 38.2MB/s]
 90%|█████████ | 132M/146M [00:04<00:00, 36.1MB/s]
 93%|█████████▎| 136M/146M [00:04<00:00, 35.3MB/s]
 95%|█████████▌| 139M/146M [00:04<00:00, 35.2MB/s]
 98%|█████████▊| 143M/146M [00:04<00:00, 35.7MB/s]
100%|██████████| 146M/146M [00:04<00:00, 34.2MB/s]
[RTN] OK: carregar o detector e o backbone ResNet-50 | 10.2s
[RTN] INICIO: ajustar ancoras e cabeca de classificacao
[RTN] OK: ajustar ancoras e cabeca de classificacao | 0.1s
[RTN] rtn/modelo > ancoras: ((16, 20, 25), (32, 40, 51), (64, 81, 102), (128, 161, 203), (256, 323, 406)); classes=2 (inclui o fundo); camadas treinaveis do backbone=5
[RTN] rtn/modelo > entrada fixa em 640x640; score_thresh=0.05, nms_thresh=0.4, detections_per_img=300
[RTN] rtn/modelo > parametros: total=36,352,630, treinaveis=36,352,630
[RTN] rtn/modelo > construcao concluida
[RTN] rtn/exp > experimento centralizado criado
[RTN] rtn/exp > dispositivo selecionado: cuda
[RTN] rtn/exp > gpu: NVIDIA H200; CUDA=12.6
[RTN] rtn/exp > treinamento: epochs=12, lr=0.0026159960682001554, momentum=0.9185585731063599, weight_decay=0.0002902988766898052, warmup=300 passos + cosseno, grad_clip=5.0
[RTN] rtn/exp > avaliacao (protocolo da tese): IoU=0.1, limiar de score=0.5, NMS entre ladrilhos=0.3
[RTN] rtn/exp > checkpoint: /tmp/rtn_optuna_7fugn7oz/trial_0.pt
[RTN] rtn/dados > montando o dataloader de treino: itens=1112, batch_size=4, shuffle=True, num_workers=0
[RTN] rtn/treino > inicio da epoca 1/12; lotes=278
[RTN] rtn/treino > scheduler: 3336 passos, aquecimento=300, cosseno ate 2.62e-05
[RTN] rtn/treino > primeiro lote: tensor=(4, 3, 640, 640), caixas=[23, 26, 10, 23]
[RTN] rtn/modelo > primeiro forward: entrada=(3, 640, 640), modo=treino
/nfs/tmp/bernardozschaber/tbdataset3/input/RetinaExperiment.py:233: UserWarning: Converting a tensor with requires_grad=True to a scalar may lead to unexpected behavior.
Consider using tensor.detach() first. (Triggered internally at /__w/pytorch/pytorch/torch/csrc/autograd/generated/python_variable_methods.cpp:820.)
  detalhes = ", ".join(f"{k}={float(v):.4f}" for k, v in perdas.items())
[RTN] rtn/treino > epoca 1/12, lote 25/278: loss=2.2171 (classification=1.6020, bbox_regression=0.6151), lr=2.20e-04
[RTN] rtn/treino > epoca 1/12, lote 50/278: loss=1.7430 (classification=1.1261, bbox_regression=0.6169), lr=4.38e-04
[RTN] rtn/treino > epoca 1/12, lote 75/278: loss=1.4267 (classification=0.8290, bbox_regression=0.5978), lr=6.56e-04
[RTN] rtn/treino > epoca 1/12, lote 100/278: loss=1.3669 (classification=0.7761, bbox_regression=0.5907), lr=8.74e-04
[RTN] rtn/treino > epoca 1/12, lote 125/278: loss=1.2054 (classification=0.6214, bbox_regression=0.5841), lr=1.09e-03
[RTN] rtn/treino > epoca 1/12, lote 150/278: loss=6.1234 (classification=5.7044, bbox_regression=0.4189), lr=1.31e-03
[RTN] rtn/treino > epoca 1/12, lote 175/278: loss=1.1446 (classification=0.6130, bbox_regression=0.5316), lr=1.53e-03
[RTN] rtn/treino > epoca 1/12, lote 200/278: loss=1.0133 (classification=0.4662, bbox_regression=0.5470), lr=1.74e-03
[RTN] rtn/treino > epoca 1/12, lote 225/278: loss=1.1355 (classification=0.6086, bbox_regression=0.5269), lr=1.96e-03
[RTN] rtn/treino > epoca 1/12, lote 250/278: loss=1.0287 (classification=0.4869, bbox_regression=0.5418), lr=2.18e-03
[RTN] rtn/treino > epoca 1/12, lote 275/278: loss=0.9745 (classification=0.4719, bbox_regression=0.5026), lr=2.40e-03
[RTN] rtn/treino > fim da epoca 1/12: loss_medio=1.5667, LOSS_CLASSIFICATION=1.0019, LOSS_BBOX_REGRESSION=0.5648, BOXES=13928.0000, lotes=278/278 (nao finitos=0), lr=2.42e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2647 MiB
[RTN] rtn/dados > montando o dataloader de treino: itens=1112, batch_size=4, shuffle=True, num_workers=0
[RTN] rtn/treino > inicio da epoca 2/12; lotes=278
[RTN] rtn/treino > epoca 2/12, lote 25/278: loss=0.8134 (classification=0.3096, bbox_regression=0.5038), lr=2.62e-03
[RTN] rtn/treino > epoca 2/12, lote 50/278: loss=1.1572 (classification=0.6691, bbox_regression=0.4881), lr=2.62e-03
[RTN] rtn/treino > epoca 2/12, lote 75/278: loss=0.8418 (classification=0.3692, bbox_regression=0.4726), lr=2.61e-03
[RTN] rtn/treino > epoca 2/12, lote 100/278: loss=0.8194 (classification=0.3612, bbox_regression=0.4582), lr=2.61e-03
[RTN] rtn/treino > epoca 2/12, lote 125/278: loss=0.7722 (classification=0.3417, bbox_regression=0.4305), lr=2.61e-03
[RTN] rtn/treino > epoca 2/12, lote 150/278: loss=0.9602 (classification=0.4911, bbox_regression=0.4691), lr=2.60e-03
[RTN] rtn/treino > epoca 2/12, lote 175/278: loss=0.8859 (classification=0.4192, bbox_regression=0.4668), lr=2.60e-03
[RTN] rtn/treino > epoca 2/12, lote 200/278: loss=1.0537 (classification=0.5995, bbox_regression=0.4542), lr=2.59e-03
[RTN] rtn/treino > epoca 2/12, lote 225/278: loss=0.7312 (classification=0.3229, bbox_regression=0.4083), lr=2.59e-03
[RTN] rtn/treino > epoca 2/12, lote 250/278: loss=0.7255 (classification=0.3327, bbox_regression=0.3928), lr=2.58e-03
[RTN] rtn/treino > epoca 2/12, lote 275/278: loss=0.7929 (classification=0.3590, bbox_regression=0.4339), lr=2.57e-03
[RTN] rtn/treino > fim da epoca 2/12: loss_medio=0.9149, LOSS_CLASSIFICATION=0.4725, LOSS_BBOX_REGRESSION=0.4424, BOXES=13724.0000, lotes=278/278 (nao finitos=0), lr=2.57e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2648 MiB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=9, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=2, acertos(IoU 0.1)=2
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=6, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=11, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=6, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=6, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=3, acertos(IoU 0.1)=3
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=9, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=6, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=17, acertos(IoU 0.1)=16
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=8, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=0, acertos(IoU 0.1)=0
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=6, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=17, acertos(IoU 0.1)=17
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=2, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=10, acertos(IoU 0.1)=10
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=24, acertos(IoU 0.1)=22
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=15, acertos(IoU 0.1)=14
[RTN] rtn/optuna > trial 0 epoca 2/12: loss_treino=0.9149, F1=0.6452 (melhor 0.6452), F1@0.5=0.6452, AP_TESE=0.4682, AP_VOC=0.8870, limiar_val=0.35, 433s
[RTN] rtn/dados > montando o dataloader de treino: itens=1112, batch_size=4, shuffle=True, num_workers=0
[RTN] rtn/treino > inicio da epoca 3/12; lotes=278
[RTN] rtn/treino > epoca 3/12, lote 25/278: loss=0.6296 (classification=0.2424, bbox_regression=0.3872), lr=2.56e-03
[RTN] rtn/treino > epoca 3/12, lote 50/278: loss=0.6479 (classification=0.2449, bbox_regression=0.4030), lr=2.55e-03
[RTN] rtn/treino > epoca 3/12, lote 75/278: loss=0.6897 (classification=0.2989, bbox_regression=0.3908), lr=2.54e-03
[RTN] rtn/treino > epoca 3/12, lote 100/278: loss=0.7362 (classification=0.3315, bbox_regression=0.4047), lr=2.53e-03
[RTN] rtn/treino > epoca 3/12, lote 125/278: loss=0.6393 (classification=0.2667, bbox_regression=0.3726), lr=2.52e-03
[RTN] rtn/treino > epoca 3/12, lote 150/278: loss=0.7182 (classification=0.3264, bbox_regression=0.3918), lr=2.50e-03
[RTN] rtn/treino > epoca 3/12, lote 175/278: loss=0.6081 (classification=0.2532, bbox_regression=0.3549), lr=2.49e-03
[RTN] rtn/treino > epoca 3/12, lote 200/278: loss=0.6306 (classification=0.2706, bbox_regression=0.3599), lr=2.47e-03
[RTN] rtn/treino > epoca 3/12, lote 225/278: loss=0.6124 (classification=0.2656, bbox_regression=0.3468), lr=2.46e-03
[RTN] rtn/treino > epoca 3/12, lote 250/278: loss=0.8323 (classification=0.3796, bbox_regression=0.4527), lr=2.44e-03
[RTN] rtn/treino > epoca 3/12, lote 275/278: loss=0.7156 (classification=0.3548, bbox_regression=0.3607), lr=2.43e-03
[RTN] rtn/treino > fim da epoca 3/12: loss_medio=0.7628, LOSS_CLASSIFICATION=0.3882, LOSS_BBOX_REGRESSION=0.3747, BOXES=13880.0000, lotes=278/278 (nao finitos=0), lr=2.42e-03
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2648 MiB
[RTN] rtn/dados > montando o dataloader de treino: itens=1112, batch_size=4, shuffle=True, num_workers=0
[RTN] rtn/treino > inicio da epoca 4/12; lotes=278
[RTN] rtn/treino > epoca 4/12, lote 25/278: loss=0.6884 (classification=0.3191, bbox_regression=0.3693), lr=2.41e-03
[RTN] rtn/treino > epoca 4/12, lote 50/278: loss=0.7723 (classification=0.3989, bbox_regression=0.3734), lr=2.39e-03
[RTN] rtn/treino > epoca 4/12, lote 75/278: loss=0.6427 (classification=0.2859, bbox_regression=0.3568), lr=2.37e-03
[RTN] rtn/treino > epoca 4/12, lote 100/278: loss=0.6091 (classification=0.2346, bbox_regression=0.3745), lr=2.35e-03
[RTN] rtn/treino > epoca 4/12, lote 125/278: loss=0.5586 (classification=0.2146, bbox_regression=0.3440), lr=2.33e-03
[RTN] rtn/treino > epoca 4/12, lote 150/278: loss=0.6555 (classification=0.2945, bbox_regression=0.3610), lr=2.30e-03
[RTN] rtn/treino > epoca 4/12, lote 175/278: loss=0.6273 (classification=0.2712, bbox_regression=0.3561), lr=2.28e-03
[RTN] rtn/treino > epoca 4/12, lote 200/278: loss=0.6417 (classification=0.2527, bbox_regression=0.3890), lr=2.26e-03
[RTN] rtn/treino > epoca 4/12, lote 225/278: loss=0.5242 (classification=0.2010, bbox_regression=0.3233), lr=2.24e-03
[RTN] rtn/treino > epoca 4/12, lote 250/278: loss=0.6522 (classification=0.2790, bbox_regression=0.3732), lr=2.21e-03
[RTN] rtn/treino > epoca 4/12, lote 275/278: loss=0.7270 (classification=0.3375, bbox_regression=0.3895), lr=2.19e-03
[RTN] rtn/treino > fim da epoca 4/12: loss_medio=0.6667, LOSS_CLASSIFICATION=0.3104, LOSS_BBOX_REGRESSION=0.3563, BOXES=13802.0000, lotes=278/278 (nao finitos=0), lr=2.19e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2648 MiB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=15, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=10, acertos(IoU 0.1)=10
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=18, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=44, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=18, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=52, acertos(IoU 0.1)=34
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=26, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=10, acertos(IoU 0.1)=8
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=8, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=12, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=10, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=33, acertos(IoU 0.1)=27
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=37, acertos(IoU 0.1)=27
[RTN] rtn/optuna > trial 0 epoca 4/12: loss_treino=0.6667, F1=0.8218 (melhor 0.8218), F1@0.5=0.8218, AP_TESE=0.8519, AP_VOC=0.9142, limiar_val=0.60, 506s
[RTN] rtn/dados > montando o dataloader de treino: itens=1112, batch_size=4, shuffle=True, num_workers=0
[RTN] rtn/treino > inicio da epoca 5/12; lotes=278
[RTN] rtn/treino > epoca 5/12, lote 25/278: loss=0.6573 (classification=0.2971, bbox_regression=0.3603), lr=2.16e-03
[RTN] rtn/treino > epoca 5/12, lote 50/278: loss=0.4890 (classification=0.1749, bbox_regression=0.3141), lr=2.13e-03
[RTN] rtn/treino > epoca 5/12, lote 75/278: loss=0.7062 (classification=0.3216, bbox_regression=0.3846), lr=2.11e-03
[RTN] rtn/treino > epoca 5/12, lote 100/278: loss=0.5176 (classification=0.2060, bbox_regression=0.3116), lr=2.08e-03
[RTN] rtn/treino > epoca 5/12, lote 125/278: loss=0.7651 (classification=0.3823, bbox_regression=0.3828), lr=2.05e-03
[RTN] rtn/treino > epoca 5/12, lote 150/278: loss=0.5859 (classification=0.2442, bbox_regression=0.3417), lr=2.03e-03
[RTN] rtn/treino > epoca 5/12, lote 175/278: loss=0.6105 (classification=0.2635, bbox_regression=0.3471), lr=2.00e-03
[RTN] rtn/treino > epoca 5/12, lote 200/278: loss=0.6197 (classification=0.2817, bbox_regression=0.3381), lr=1.97e-03
[RTN] rtn/treino > epoca 5/12, lote 225/278: loss=0.7887 (classification=0.4039, bbox_regression=0.3848), lr=1.94e-03
[RTN] rtn/treino > epoca 5/12, lote 250/278: loss=0.5773 (classification=0.2495, bbox_regression=0.3278), lr=1.91e-03
[RTN] rtn/treino > epoca 5/12, lote 275/278: loss=0.6594 (classification=0.3181, bbox_regression=0.3414), lr=1.88e-03
[RTN] rtn/treino > fim da epoca 5/12: loss_medio=0.6507, LOSS_CLASSIFICATION=0.3055, LOSS_BBOX_REGRESSION=0.3452, BOXES=13795.0000, lotes=278/278 (nao finitos=0), lr=1.88e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2648 MiB
[RTN] rtn/dados > montando o dataloader de treino: itens=1112, batch_size=4, shuffle=True, num_workers=0
[RTN] rtn/treino > inicio da epoca 6/12; lotes=278
[RTN] rtn/treino > epoca 6/12, lote 25/278: loss=0.6419 (classification=0.2780, bbox_regression=0.3639), lr=1.85e-03
[RTN] rtn/treino > epoca 6/12, lote 50/278: loss=0.5327 (classification=0.2239, bbox_regression=0.3088), lr=1.81e-03
[RTN] rtn/treino > epoca 6/12, lote 75/278: loss=0.6438 (classification=0.2735, bbox_regression=0.3704), lr=1.78e-03
[RTN] rtn/treino > epoca 6/12, lote 100/278: loss=0.6347 (classification=0.2884, bbox_regression=0.3463), lr=1.75e-03
[RTN] rtn/treino > epoca 6/12, lote 125/278: loss=0.6150 (classification=0.2737, bbox_regression=0.3413), lr=1.72e-03
[RTN] rtn/treino > epoca 6/12, lote 150/278: loss=0.6150 (classification=0.2905, bbox_regression=0.3245), lr=1.69e-03
[RTN] rtn/treino > epoca 6/12, lote 175/278: loss=0.5987 (classification=0.2677, bbox_regression=0.3310), lr=1.66e-03
[RTN] rtn/treino > epoca 6/12, lote 200/278: loss=0.5994 (classification=0.2546, bbox_regression=0.3448), lr=1.62e-03
[RTN] rtn/treino > epoca 6/12, lote 225/278: loss=0.6360 (classification=0.2811, bbox_regression=0.3549), lr=1.59e-03
[RTN] rtn/treino > epoca 6/12, lote 250/278: loss=0.6346 (classification=0.2919, bbox_regression=0.3427), lr=1.56e-03
[RTN] rtn/treino > epoca 6/12, lote 275/278: loss=0.6091 (classification=0.2439, bbox_regression=0.3652), lr=1.53e-03
[RTN] rtn/treino > fim da epoca 6/12: loss_medio=0.6293, LOSS_CLASSIFICATION=0.2874, LOSS_BBOX_REGRESSION=0.3419, BOXES=13756.0000, lotes=278/278 (nao finitos=0), lr=1.52e-03
[RTN] rtn/treino > memoria CUDA: alocada=450 MiB, pico=2648 MiB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=12, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=5, acertos(IoU 0.1)=5
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=6, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=18, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=32, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=15, acertos(IoU 0.1)=11
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=39, acertos(IoU 0.1)=27
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=25, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=10, acertos(IoU 0.1)=8
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=4, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=11, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=22, acertos(IoU 0.1)=22
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=33, acertos(IoU 0.1)=28
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=36, acertos(IoU 0.1)=28
[RTN] rtn/optuna > trial 0 epoca 6/12: loss_treino=0.6293, F1=0.8304 (melhor 0.8304), F1@0.5=0.8304, AP_TESE=0.7940, AP_VOC=0.9019, limiar_val=0.50, 492s
[RTN] rtn/dados > montando o dataloader de treino: itens=1112, batch_size=4, shuffle=True, num_workers=0
[RTN] rtn/treino > inicio da epoca 7/12; lotes=278
[RTN] rtn/treino > epoca 7/12, lote 25/278: loss=0.6557 (classification=0.3047, bbox_regression=0.3511), lr=1.49e-03
[RTN] rtn/treino > epoca 7/12, lote 50/278: loss=0.5937 (classification=0.2688, bbox_regression=0.3249), lr=1.45e-03
[RTN] rtn/treino > epoca 7/12, lote 75/278: loss=0.6147 (classification=0.2602, bbox_regression=0.3545), lr=1.42e-03
[RTN] rtn/treino > epoca 7/12, lote 100/278: loss=0.6329 (classification=0.2826, bbox_regression=0.3502), lr=1.39e-03
[RTN] rtn/treino > epoca 7/12, lote 125/278: loss=0.5406 (classification=0.2241, bbox_regression=0.3166), lr=1.35e-03
[RTN] rtn/treino > epoca 7/12, lote 150/278: loss=0.6140 (classification=0.2527, bbox_regression=0.3613), lr=1.32e-03
[RTN] rtn/treino > epoca 7/12, lote 175/278: loss=0.7317 (classification=0.3574, bbox_regression=0.3743), lr=1.29e-03
[RTN] rtn/treino > epoca 7/12, lote 200/278: loss=0.6334 (classification=0.2848, bbox_regression=0.3486), lr=1.25e-03
[RTN] rtn/treino > epoca 7/12, lote 225/278: loss=0.5937 (classification=0.2535, bbox_regression=0.3401), lr=1.22e-03
[RTN] rtn/treino > epoca 7/12, lote 250/278: loss=0.7347 (classification=0.3505, bbox_regression=0.3842), lr=1.19e-03
[RTN] rtn/treino > epoca 7/12, lote 275/278: loss=0.5459 (classification=0.2163, bbox_regression=0.3297), lr=1.15e-03
[RTN] rtn/treino > fim da epoca 7/12: loss_medio=0.6149, LOSS_CLASSIFICATION=0.2805, LOSS_BBOX_REGRESSION=0.3344, BOXES=13786.0000, lotes=278/278 (nao finitos=0), lr=1.15e-03
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2648 MiB
[RTN] rtn/dados > montando o dataloader de treino: itens=1112, batch_size=4, shuffle=True, num_workers=0
[RTN] rtn/treino > inicio da epoca 8/12; lotes=278
[RTN] rtn/treino > epoca 8/12, lote 25/278: loss=0.4489 (classification=0.1769, bbox_regression=0.2720), lr=1.12e-03
[RTN] rtn/treino > epoca 8/12, lote 50/278: loss=0.4922 (classification=0.1963, bbox_regression=0.2959), lr=1.08e-03
[RTN] rtn/treino > epoca 8/12, lote 75/278: loss=0.5556 (classification=0.2207, bbox_regression=0.3349), lr=1.05e-03
[RTN] rtn/treino > epoca 8/12, lote 100/278: loss=0.4511 (classification=0.1314, bbox_regression=0.3197), lr=1.02e-03
[RTN] rtn/treino > epoca 8/12, lote 125/278: loss=0.5402 (classification=0.2310, bbox_regression=0.3092), lr=9.86e-04
[RTN] rtn/treino > epoca 8/12, lote 150/278: loss=0.6401 (classification=0.2818, bbox_regression=0.3583), lr=9.54e-04
[RTN] rtn/treino > epoca 8/12, lote 175/278: loss=0.6633 (classification=0.3231, bbox_regression=0.3402), lr=9.22e-04
[RTN] rtn/treino > epoca 8/12, lote 200/278: loss=0.5146 (classification=0.2351, bbox_regression=0.2795), lr=8.90e-04
[RTN] rtn/treino > epoca 8/12, lote 225/278: loss=0.6582 (classification=0.3127, bbox_regression=0.3455), lr=8.59e-04
[RTN] rtn/treino > epoca 8/12, lote 250/278: loss=0.5743 (classification=0.2278, bbox_regression=0.3465), lr=8.27e-04
[RTN] rtn/treino > epoca 8/12, lote 275/278: loss=0.6788 (classification=0.3291, bbox_regression=0.3497), lr=7.97e-04
[RTN] rtn/treino > fim da epoca 8/12: loss_medio=0.6013, LOSS_CLASSIFICATION=0.2674, LOSS_BBOX_REGRESSION=0.3339, BOXES=13816.0000, lotes=278/278 (nao finitos=0), lr=7.93e-04
[RTN] rtn/treino > memoria CUDA: alocada=451 MiB, pico=2648 MiB
[RTN] rtn/aval > validacao 1/20: arquivo=S1F2.jpg, anotadas=14, predicoes>=0.5=13, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 2/20: arquivo=S2F18.jpg, anotadas=13, predicoes>=0.5=14, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 3/20: arquivo=S5F24.jpg, anotadas=17, predicoes>=0.5=6, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 4/20: arquivo=S1F18.jpg, anotadas=7, predicoes>=0.5=7, acertos(IoU 0.1)=7
[RTN] rtn/aval > validacao 5/20: arquivo=S8F18.jpg, anotadas=13, predicoes>=0.5=18, acertos(IoU 0.1)=13
[RTN] rtn/aval > validacao 6/20: arquivo=S3F4.jpg, anotadas=24, predicoes>=0.5=38, acertos(IoU 0.1)=20
[RTN] rtn/aval > validacao 7/20: arquivo=S4F2.jpg, anotadas=14, predicoes>=0.5=14, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 8/20: arquivo=S7F11.jpg, anotadas=4, predicoes>=0.5=6, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 9/20: arquivo=S2F16.jpg, anotadas=14, predicoes>=0.5=16, acertos(IoU 0.1)=12
[RTN] rtn/aval > validacao 10/20: arquivo=S3F20.jpg, anotadas=40, predicoes>=0.5=44, acertos(IoU 0.1)=31
[RTN] rtn/aval > validacao 11/20: arquivo=S7F19.jpg, anotadas=19, predicoes>=0.5=25, acertos(IoU 0.1)=19
[RTN] rtn/aval > validacao 12/20: arquivo=S6F6.jpg, anotadas=1, predicoes>=0.5=1, acertos(IoU 0.1)=1
[RTN] rtn/aval > validacao 13/20: arquivo=S7F5.jpg, anotadas=9, predicoes>=0.5=11, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 14/20: arquivo=S5F7.jpg, anotadas=6, predicoes>=0.5=7, acertos(IoU 0.1)=6
[RTN] rtn/aval > validacao 15/20: arquivo=S7F9.jpg, anotadas=9, predicoes>=0.5=11, acertos(IoU 0.1)=9
[RTN] rtn/aval > validacao 16/20: arquivo=S1F12.jpg, anotadas=22, predicoes>=0.5=21, acertos(IoU 0.1)=21
[RTN] rtn/aval > validacao 17/20: arquivo=S6F19.jpg, anotadas=6, predicoes>=0.5=5, acertos(IoU 0.1)=4
[RTN] rtn/aval > validacao 18/20: arquivo=S2F19.jpg, anotadas=14, predicoes>=0.5=17, acertos(IoU 0.1)=14
[RTN] rtn/aval > validacao 19/20: arquivo=S7F23.jpg, anotadas=30, predicoes>=0.5=37, acertos(IoU 0.1)=29
[RTN] rtn/aval > validacao 20/20: arquivo=S3F12.jpg, anotadas=30, predicoes>=0.5=37, acertos(IoU 0.1)=29
[RTN] rtn/optuna > trial 0 epoca 8/12: loss_treino=0.6013, F1=0.8379 (melhor 0.8379), F1@0.5=0.8379, AP_TESE=0.8366, AP_VOC=0.9109, limiar_val=0.50, 495s
[RTN] rtn/dados > montando o dataloader de treino: itens=1112, batch_size=4, shuffle=True, num_workers=0
[RTN] rtn/treino > inicio da epoca 9/12; lotes=278
[RTN] rtn/treino > epoca 9/12, lote 25/278: loss=0.6761 (classification=0.3225, bbox_regression=0.3536), lr=7.63e-04
[RTN] rtn/treino > epoca 9/12, lote 50/278: loss=0.6071 (classification=0.2841, bbox_regression=0.3230), lr=7.32e-04
[RTN] rtn/treino > epoca 9/12, lote 75/278: loss=0.3782 (classification=0.0954, bbox_regression=0.2828), lr=7.03e-04
[RTN] rtn/treino > epoca 9/12, lote 100/278: loss=0.6458 (classification=0.3158, bbox_regression=0.3300), lr=6.74e-04
[RTN] rtn/treino > epoca 9/12, lote 125/278: loss=0.8254 (classification=0.4325, bbox_regression=0.3929), lr=6.45e-04
[RTN] rtn/treino > epoca 9/12, lote 150/278: loss=0.6434 (classification=0.2723, bbox_regression=0.3711), lr=6.16e-04
[RTN] rtn/treino > epoca 9/12, lote 175/278: loss=0.6502 (classification=0.2992, bbox_regression=0.3510), lr=5.89e-04
