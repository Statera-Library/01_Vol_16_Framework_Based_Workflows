**Volume 16. Framework Based Workflows**

# 03. PyTorch Training Pipelines

## 03.00 PyTorch Overview

![](images/image1.png){width="7.268055555555556in" height="7.268055555555556in"}

파이토치(PyTorch)는 수치 연산(Numerical Computation), 신경망 개발(Neural Network Development), 자동 미분(Automatic Differentiation), 하드웨어 가속 기계학습(Hardware-Accelerated Machine Learning)을 지원하도록 설계된 오픈소스 딥러닝 프레임워크(Open-Source Deep Learning Framework)이다. 파이썬(Python) 중심의 프로그래밍 인터페이스는 AI 모델 개발, 실험 수행, 운영 환경 중심의 학습 파이프라인(Training Pipeline) 구축을 위한 유연한 환경을 제공한다. 학술 연구와 산업용 AI 엔지니어링(Industrial AI Engineering) 분야에서 널리 활용된다.

파이토치의 기본 설계 철학(Design Philosophy)은 유연성(Flexibility), 투명성(Transparency), 연산 과정에 대한 명시적 제어(Explicit Control)를 강조한다. 개발자는 데이터 준비(Data Preparation), 모델 아키텍처(Model Architecture), 순전파(Forward Propagation), 손실 계산(Loss Computation), 기울기 계산(Gradient Calculation), 매개변수 최적화(Parameter Optimization)를 직접 관리할 수 있다. 이러한 접근 방식은 딥러닝의 내부 메커니즘을 이해하고 사용자 정의 학습 알고리즘(Customized Learning Algorithm)을 구현하는 데 특히 적합하다.

파이토치는 기본적으로 즉시 실행(Eager Execution) 방식을 사용하며, 파이썬 명령문이 평가되는 즉시 연산을 수행한다. 중간 결과(Intermediate Results)를 직접 확인할 수 있으므로 개발자는 일반적인 디버깅 도구(Debugging Tools)와 프로그래밍 기법을 활용할 수 있다. 전통적인 정적 그래프(Static Graph) 접근 방식과 달리 즉시 실행은 학습 과정에서 동적 모델 동작(Dynamic Model Behavior), 조건부 연산(Conditional Computation), 유연한 제어 흐름(Control Flow)을 지원한다.

텐서(Tensor)는 파이토치의 기본 연산 객체(Computational Object)이다. 텐서는 다차원 수치 배열(Multidimensional Numerical Array)을 표현하며, 행렬 곱셈(Matrix Multiplication), 브로드캐스팅(Broadcasting), 인덱싱(Indexing), 형태 변경(Reshaping), 집계(Aggregation)와 같은 수학적 연산을 지원한다. 입력 샘플(Input Samples), 모델 매개변수(Model Parameters), 중간 활성화(Intermediate Activations), 기울기(Gradients), 예측 결과(Prediction Results)를 표현할 수 있다. 텐서 연산은 신경망 학습과 추론(Inference)의 계산적 기반을 제공한다.

파이토치 텐서는 CPU, GPU 및 기타 지원되는 하드웨어 가속기(Hardware Accelerators)에서 동작할 수 있다. 장치 관리(Device Management)를 통해 개발자는 서로 다른 연산 환경 간에 텐서와 신경망 매개변수를 이동할 수 있다. GPU 가속(GPU Acceleration)은 대규모 행렬 연산(Matrix Operations), 합성곱 계층(Convolutional Layers), 어텐션 메커니즘(Attention Mechanisms)의 성능을 크게 향상시킨다. 효율적인 실행을 위해서는 올바른 장치 배치(Device Placement)와 메모리 관리(Memory Management)가 필수적이다.

자동 미분(Automatic Differentiation)은 파이토치의 자동 미분 시스템(Autograd System)을 통해 제공된다. 순전파 과정에서 Autograd는 기울기 계산이 필요한 텐서와 관련된 미분 가능한 연산(Differentiable Operations)을 기록하고 동적 계산 그래프(Dynamic Computation Graph)를 구성한다. 역전파(Backward Propagation) 과정에서는 연쇄 법칙(Chain Rule)을 적용하여 학습 가능한 매개변수(Trainable Parameters)에 대한 기울기를 계산한다. 이러한 기울기를 통해 최적화 알고리즘(Optimization Algorithm)은 신경망 매개변수를 갱신할 수 있다.

torch.nn 패키지는 신경망을 구성하기 위한 핵심 추상화(Abstraction)를 제공한다. Module 클래스를 통해 개발자는 학습 가능한 매개변수, 영속적 버퍼(Persistent Buffers), 순방향 연산 로직(Forward Computation Logic)을 포함하는 재사용 가능한 연산 구성 요소(Reusable Computational Components)를 정의할 수 있다. 표준 계층(Standard Layers), 활성화 함수(Activation Functions), 정규화 기법(Normalization Methods), 손실 함수(Loss Functions)를 결합하여 단순한 분류기부터 대규모 기반 모델(Foundation Models)에 이르는 계층적 아키텍처(Hierarchical Architecture)를 구성할 수 있다.

데이터 관리(Data Management)는 파이토치 학습 파이프라인의 또 다른 핵심 구성 요소이다. 데이터셋(Dataset) 추상화는 개별 샘플과 해당 목표값(Targets)에 접근하는 방식을 정의하며, 데이터 로더(DataLoader)는 배치 구성(Batching), 샘플링(Sampling), 무작위 섞기(Shuffling), 병렬 데이터 로딩(Parallel Data Loading)을 관리한다. 데이터 접근과 모델 연산을 분리하면 모듈성(Modularity)이 향상되고 학습, 검증, 테스트 환경 전반에서 일관된 전처리(Preprocessing)를 수행할 수 있다.

일반적인 파이토치 학습 루프(Training Loop)는 모델 최적화의 주요 단계를 명시적으로 조정한다. 각 반복 과정(Iteration)에서는 배치를 가져오고, 데이터를 선택된 장치로 이동하며, 순전파를 수행하고, 손실과 기울기를 계산한 후 모델 매개변수를 갱신한다. 파이토치는 기본적으로 기울기를 누적(Gradient Accumulation)하므로 일반적으로 다음 최적화 주기가 시작되기 전에 기존 기울기를 초기화한다. 이러한 명시적 구조는 세부적인 사용자 정의(Customization)를 지원한다.

torch.optim 패키지는 확률적 경사 하강법(Stochastic Gradient Descent), Adam, AdamW와 같은 최적화 알고리즘을 제공한다. 이러한 알고리즘은 계산된 기울기를 활용하여 각각의 갱신 규칙(Update Rules)에 따라 모델 매개변수를 수정한다. 학습률 스케줄러(Learning Rate Scheduler)는 학습 과정 전반에 걸쳐 최적화 동작을 조정한다. 적절한 최적화 알고리즘, 학습률(Learning Rate), 스케줄링 전략(Scheduling Strategy)을 선택하는 것은 수렴(Convergence), 안정성(Stability), 일반화(Generalization)에 중요하다.

검증 및 테스트 파이프라인(Validation and Testing Pipeline)은 일반적으로 학습 루프와 분리하여 구현한다. 검증(Validation)은 개발 과정에서 모델 성능을 평가하고 하이퍼파라미터 선택(Hyperparameter Selection)을 지원하며, 테스트(Testing)는 이전에 접하지 않은 데이터에 대한 최종 성능을 추정한다. 파이토치는 평가 모드(Evaluation Mode)와 기울기 계산 비활성화 실행(Gradient-Disabled Execution)을 제공하여 계층의 동작을 제어하고 평가 과정에서 불필요한 연산 및 메모리 오버헤드(Memory Overhead)를 줄인다.

체크포인트 관리(Checkpoint Management)는 학습 진행 상태를 저장하고 복구할 수 있도록 한다. 파이토치는 일반적으로 상태 사전(State Dictionary)을 통해 모델 매개변수를 저장하며, 최적화 알고리즘 상태(Optimizer State), 스케줄러 상태(Scheduler State), 에포크 정보(Epoch Information), 성능 측정값(Performance Measurements)을 함께 저장할 수 있다. 최적 모델(Best Model)과 마지막 모델(Last Model)의 체크포인트를 별도로 유지하면 모델 선택과 중단된 학습의 복구를 모두 지원할 수 있다. 재현 가능한 학습 재개를 위해 추가적인 난수 상태(Random States)가 필요할 수도 있다.

혼합 정밀도 학습(Mixed Precision Training)은 서로 다른 수치 정밀도(Numerical Precision)를 결합하여 연산 효율성을 향상시키고 메모리 사용량을 줄이는 기법이다. 파이토치의 자동 혼합 정밀도(Automatic Mixed Precision, AMP)는 지원되는 연산에 적합한 정밀도를 선택하면서 필요한 경우 높은 정밀도를 유지한다. 기울기 스케일링(Gradient Scaling)은 FP16 학습 과정에서 수치적 언더플로(Numerical Underflow)를 방지하는 데 도움을 준다. 성능 향상 수준은 하드웨어 기능과 모델의 특성에 따라 달라진다.

평가 지표(Evaluation Metrics)는 학습 손실(Training Loss)을 넘어 모델 품질에 대한 정량적 근거(Quantitative Evidence)를 제공한다. 파이토치 워크플로는 토치메트릭스(TorchMetrics)를 통합하여 정확도(Accuracy), 정밀도(Precision), 재현율(Recall), F1 점수(F1-Score), 회귀 오차(Regression Errors) 및 기타 작업별 측정 지표를 계산할 수 있다. 상태 기반 지표 누적(Stateful Metric Accumulation)은 여러 배치에 걸쳐 일관된 평가를 지원한다. 배치 크기가 서로 다르거나 여러 장치에서 분산 학습을 수행하는 경우에는 올바른 지표 집계(Metric Aggregation)가 특히 중요하다.

파이토치는 단일 장치의 연산 용량을 초과하는 작업 부하(Workload)를 처리하기 위한 분산 학습(Distributed Training)도 지원한다. 분산 데이터 병렬 처리(DistributedDataParallel, DDP)는 여러 모델 복제본(Model Replicas) 간의 기울기를 동기화하며, 완전 샤딩 데이터 병렬 처리(Fully Sharded Data Parallel, FSDP)는 참여 장치에 모델 상태를 분산할 수 있다. 이러한 메커니즘을 통해 더 큰 모델과 데이터셋을 효율적으로 처리할 수 있지만, 통신 오버헤드(Communication Overhead)와 작업 부하 균형(Workload Balance)이 확장성(Scalability)에 영향을 미친다.

현대적인 파이토치 워크플로는 실행 성능(Execution Performance)과 배포 이식성(Deployment Portability)을 향상시키기 위해 컴파일(Compilation) 및 모델 내보내기(Model Export) 기술을 통합한다. torch.compile 인터페이스는 호환되는 연산을 최적화하며, torch.export는 후속 배포 워크플로(Downstream Deployment Workflow)에 활용할 수 있는 모델 표현(Model Representation)을 추출한다. 토치스크립트(TorchScript)는 기존 시스템(Legacy Systems)에서 여전히 활용되지만, 새로운 프로젝트에서는 일반적으로 최신 컴파일 및 내보내기 메커니즘을 선호한다.

파이토치 생태계(PyTorch Ecosystem)는 핵심 연산 프레임워크를 넘어 다양한 영역으로 확장된다. 토치비전(TorchVision)과 토치오디오(TorchAudio) 등의 라이브러리는 분야별 특화 기능(Domain-Specific Functionality)을 제공하며, 외부 생태계에서는 사전 학습 모델(Pretrained Models), 특화된 학습 유틸리티(Training Utilities), 배포 통합 기능(Deployment Integration)을 제공한다. 이러한 자원은 구현에 필요한 노력을 줄이고 컴퓨터 비전(Computer Vision), 자연어 처리(Natural Language Processing), 로보틱스(Robotics), 생성형 인공지능(Generative AI) 분야의 응용을 지원한다.

신뢰할 수 있는 파이토치 파이프라인을 구축하려면 체계적인 실험 추적(Experiment Tracking)과 재현성 관리(Reproducibility Management)가 필요하다. 데이터셋 버전(Dataset Version), 난수 시드(Random Seed), 소프트웨어 의존성(Software Dependencies), 하드웨어 구성(Hardware Configuration), 하이퍼파라미터(Hyperparameters), 평가 결과(Evaluation Results)를 일관되게 기록해야 한다. 결정론적 실행 설정(Deterministic Execution Settings)은 재현성을 향상시킬 수 있지만 성능상의 절충(Performance Trade-Off)을 초래할 수 있다. 서로 다른 플랫폼에서 완전히 동일한 결과가 항상 보장되는 것은 아니다.

프레임워크 기반 AI 엔지니어링(Framework-Based AI Engineering)에서 파이토치는 데이터 준비, 모델 정의, 최적화, 평가, 체크포인트 관리, 가속 및 배포를 연결하는 포괄적인 기반을 제공한다. 명시적 프로그래밍 모델(Explicit Programming Model)은 상당한 유연성을 제공하는 동시에 체계적인 엔지니어링 실무(Engineering Practices)를 요구한다. 이러한 상호 연결된 구성 요소를 이해하는 것은 신뢰성(Reliability), 확장성(Scalability), 유지보수성(Maintainability)을 갖춘 AI 학습 파이프라인을 구축하는 데 필수적이다.

## 03.01 PyTorch Installation and Check [w/Code]

![](images/image2.png){width="7.268055555555556in" height="7.268055555555556in"}

파이토치(PyTorch) 설치 및 환경 검증(Environment Verification)은 신뢰할 수 있는 파이토치 학습 파이프라인(PyTorch Training Pipeline)을 구축하기 위한 초기 엔지니어링 단계이다. 신경망(Neural Network), 데이터 로더(Data Loader), 최적화 절차(Optimization Procedure), 평가 워크플로(Evaluation Workflow)를 구현하기 전에 안정적인 연산 환경(Computational Environment)을 구축해야 한다. 올바르게 구성된 설치 환경은 텐서 연산(Tensor Operation), 자동 미분(Automatic Differentiation), 하드웨어 가속(Hardware Acceleration), 모델 학습(Model Training)이 일관되게 실행될 수 있도록 보장한다.

설치 과정은 단순한 소프트웨어 준비 작업이 아니라 인공지능 시스템 엔지니어링(AI System Engineering)의 필수 구성 요소로 간주해야 한다. 파이토치는 파이썬 인터프리터(Python Interpreter), 운영체제(Operating System), 하드웨어 드라이버(Hardware Driver), 수치 연산 라이브러리(Numerical Library), 가속기 런타임(Accelerator Runtime)과 상호작용한다. 이러한 구성 요소 간의 비호환성(Incompatibility)은 실행 실패, 연산 성능 저하, 예상하지 못한 수치적 동작(Numerical Behavior), 실험 결과의 재현 어려움을 초래할 수 있다.

첫 번째 고려 사항은 적절한 운영체제와 파이썬 환경(Python Environment)을 선택하는 것이다. 파이토치는 리눅스(Linux), 윈도우(Windows), 맥OS(macOS)를 포함한 주요 운영체제를 지원하지만, 하드웨어 가속 기능은 플랫폼에 따라 다르다. 리눅스는 서버 기반 학습(Server-Based Training)과 분산 컴퓨팅(Distributed Computing)에 널리 활용되며, 윈도우와 맥OS는 개발, 실험, 교육 및 로컬 모델 검증(Local Model Validation)에 편리한 환경을 제공한다.

파이토치를 설치하기 전에 파이썬 버전 호환성(Python Version Compatibility)을 확인해야 한다. 파이토치의 각 릴리스(Release)는 특정 범위의 파이썬 버전을 지원하며, 새롭게 출시된 파이썬 인터프리터는 즉시 완전한 생태계 지원(Ecosystem Support)을 제공받지 못할 수 있다. 개발자는 전체 프로젝트 환경과의 호환성을 유지하면서 파이토치 및 관련 라이브러리의 요구 사항을 충족하는 지원 버전을 선택해야 한다.

가상 환경(Virtual Environment)은 프로젝트 의존성(Project Dependency)을 격리하기 위한 효과적인 메커니즘을 제공한다. 파이썬 venv, 콘다(Conda) 및 기타 환경 관리 도구(Environment Management Tool)를 활용하면 서로 다른 인공지능 프로젝트에 대해 독립적인 환경 구성을 유지할 수 있다. 환경 격리(Environment Isolation)는 패키지 버전 충돌을 방지하고, 의도하지 않은 의존성 변경을 줄이며, 동일한 워크스테이션(Workstation)이나 학습 서버(Training Server)에서 여러 파이토치 환경이 공존할 수 있도록 한다.

가상 환경은 python -m venv .venv 명령어를 사용하여 생성할 수 있다. 환경을 활성화한 이후에는 현재 활성화된 파이썬 인터프리터와 패키지 설치 위치(Package Installation Location)를 확인해야 한다. 독립적으로 pip 명령어를 실행하는 대신 python -m pip를 사용하면 패키지가 의도한 파이썬 환경에 설치되도록 할 수 있으며, 특히 하나의 시스템에 여러 인터프리터가 존재하는 경우 유용하다.

파이토치 설치 패키지(Installation Package)는 대상 연산 하드웨어(Computational Hardware)에 따라 선택해야 한다. CPU 전용 설치(CPU-Only Installation)는 입문 실습, 경량 실험(Lightweight Experiment), 전처리 작업(Preprocessing Operation), 기능 검증(Functional Verification)에 적합하다. GPU 지원 설치(GPU-Enabled Installation)는 연산 집약적인 신경망 학습, 대규모 텐서 연산, 컴퓨터 비전(Computer Vision), 자연어 처리(Natural Language Processing), 기반 모델(Foundation Model) 개발에 더욱 적합하다.

엔비디아(NVIDIA) GPU 환경에서 쿠다(CUDA)는 파이토치가 사용하는 주요 하드웨어 가속 인터페이스(Hardware Acceleration Interface)이다. 개발자는 엔비디아 장치 드라이버(Device Driver), 파이토치 배포판(PyTorch Distribution)과 연계된 쿠다 런타임(CUDA Runtime), 별도로 설치되는 쿠다 툴킷(CUDA Toolkit)을 구분해야 한다. 이러한 구성 요소는 서로 다른 역할을 수행하며, 구성 요소 간의 호환성은 선택된 환경에서 GPU 가속 연산이 성공적으로 실행될 수 있는지를 결정한다.

공식적으로 사전 빌드된 파이토치 쿠다 패키지(Prebuilt PyTorch CUDA Package)는 일반적인 모델 학습에 필요한 쿠다 런타임 의존성을 포함하거나 함께 설치한다. 따라서 시스템 전체에 완전한 쿠다 툴킷을 설치하는 것이 항상 필요한 것은 아니다. 그러나 사용자 정의 쿠다 확장(Custom CUDA Extension)을 컴파일하거나 특수 커널(Specialized Kernel)을 개발하고, 소스 코드(Source Code)에서 파이토치를 빌드하는 경우에는 호환되는 로컬 쿠다 툴킷, 컴파일러(Compiler), 추가 개발 라이브러리가 필요할 수 있다.

GPU 지원 파이토치 배포판을 설치하기 전에 엔비디아 드라이버를 검증해야 한다. nvidia-smi 명령어는 감지된 GPU 장치, 드라이버 버전(Driver Version), 메모리 사용량(Memory Utilization), 실행 중인 프로세스(Running Process)에 대한 정보를 제공한다. 이 유틸리티에 표시되는 쿠다 버전은 드라이버가 지원하는 쿠다 호환성 수준(CUDA Compatibility Level)을 나타내며, 운영체제에 실제로 설치된 쿠다 툴킷의 버전을 반드시 의미하는 것은 아니다.

지원되는 파이썬 버전, 가속기 구성(Accelerator Configuration), 패키지 저장소(Package Repository)는 시간이 지남에 따라 변경되므로 설치 명령어는 파이토치 공식 설치 선택 도구(Official Installation Selector)를 통해 확인해야 한다. 일반적인 설치에는 python -m pip install torch torchvision torchaudio 명령어를 사용하며, 필요한 경우 적절한 패키지 인덱스(Package Index)를 지정한다. 의도한 연산 백엔드(Computational Backend)를 명시적으로 선택하면 호환되지 않는 배포판을 설치할 가능성을 줄일 수 있다.

torch 패키지는 기본적인 텐서 연산, 자동 미분 엔진(Automatic Differentiation Engine), 신경망 모듈(Neural Network Module), 최적화 알고리즘(Optimization Algorithm), 연산 인터페이스(Computational Interface)를 제공한다. 토치비전(TorchVision)은 컴퓨터 비전 데이터세트(Dataset), 변환(Transformation), 사전 학습 모델(Pretrained Model), 특수 연산자(Specialized Operator)를 통해 파이토치의 기능을 확장한다. 토치오디오(TorchAudio)는 지원되는 환경에서 오디오 관련 기능을 제공한다. 이러한 추가 패키지는 프로젝트 요구 사항과 버전 호환성에 따라 설치해야 한다.

설치 이후의 초기 검증 절차(Initial Verification Procedure)는 의도한 파이썬 인터프리터에서 torch 패키지를 불러오는 것으로 시작한다. import torch를 실행한 후 print(torch.**version**)을 실행하면 패키지를 정상적으로 불러올 수 있는지 확인하고 설치된 버전을 식별할 수 있다. 성공적인 패키지 불러오기(Import)는 기본적인 패키지 가용성(Package Availability)을 확인하지만, 가속기 연산, 외부 라이브러리 또는 전체 학습 워크플로가 정상적으로 작동한다는 것을 독립적으로 보장하지는 않는다.

불러온 패키지의 실제 설치 위치(Physical Installation Location)는 torch.\\_\\_file__을 통해 확인할 수 있다. 이러한 검증은 개발자가 여러 가상 환경, 파이썬 설치 환경 또는 개발 도구(Development Tool)를 유지하는 경우 특히 유용하다. 예상하지 못한 패키지 위치는 인터프리터 구성 오류(Interpreter Configuration Error), 환경 활성화 실패(Environment Activation Failure), 충돌하는 모듈 이름이 포함된 디렉터리에서의 의도하지 않은 패키지 불러오기를 나타낼 수 있다.

쿠다 가용성(CUDA Availability)은 torch.cuda.is_available()을 사용하여 확인할 수 있다. True 결과는 현재 파이토치 프로세스가 설치된 백엔드를 통해 쿠다 호환 장치(CUDA-Compatible Device)에 접근할 수 있음을 나타낸다. 추가 정보는 torch.cuda.device_count(), torch.cuda.get_device_name(0), torch.version.cuda를 통해 확인할 수 있다. 특정 장치에 대한 조회(Device-Specific Query)는 쿠다 장치가 사용 가능한지 확인한 이후에만 실행해야 한다.

False 결과가 반드시 하드웨어 결함(Hardware Failure)을 의미하는 것은 아니다. 가능한 원인으로는 CPU 전용 파이토치 설치, 호환되지 않는 엔비디아 드라이버, 사용 불가능한 GPU 장치, 제한된 컨테이너 권한(Container Permission), 잘못된 환경 구성 등이 있다. 체계적인 진단(Systematic Diagnosis)은 운영체제 수준의 장치 인식(Device Recognition)에서 시작하여 드라이버 호환성, 패키지 선택, 인터프리터 검증, 런타임 초기화(Runtime Initialization) 순서로 진행해야 한다.

대체 하드웨어 가속 환경(Alternative Hardware Acceleration Environment)에는 해당 환경에 적합한 검증 절차가 필요하다. 지원되는 애플(Apple) 시스템에서는 torch.backends.mps.is_available()을 사용하여 메탈 성능 셰이더(Metal Performance Shaders, MPS) 백엔드를 확인할 수 있다. 지원되는 AMD GPU 환경에서는 ROCm 기반 파이토치 배포판을 사용할 수 있다. ROCm 빌드는 일반적으로 호환성을 위해 torch.cuda 인터페이스를 제공하지만, 백엔드별 설치 요구 사항과 하드웨어 제약 사항(Hardware Limitation)을 별도로 고려해야 한다.

이식 가능한 학습 파이프라인(Portable Training Pipeline)은 모든 실행 환경에 엔비디아 GPU가 존재한다고 가정하는 대신 명시적인 장치 선택(Explicit Device Selection)을 구현해야 한다. 일반적인 장치 선택 절차는 사용 가능한 가속기를 우선적으로 선택하고, 가속기를 사용할 수 없는 경우 CPU를 사용한다. 그러나 GPU 가속을 명시적으로 요구하는 운영 환경의 학습 구성(Production Training Configuration)은 성능이 저하된 상태로 조용히 실행을 지속하기보다 필요한 장치를 사용할 수 없을 때 명확한 오류 메시지(Error Message)와 함께 종료되어야 한다.

기본적인 텐서 실행(Basic Tensor Execution)은 단순한 패키지 불러오기보다 더욱 의미 있는 설치 검증을 제공한다. 개발자는 torch.rand 또는 torch.randn을 사용하여 무작위 텐서(Random Tensor)를 생성하고, 덧셈(Addition), 곱셈(Multiplication), 행렬 곱셈(Matrix Multiplication), 축소 연산(Reduction Operation)을 수행할 수 있다. 이러한 테스트는 수치 연산 엔진(Numerical Execution Engine)이 정상적으로 작동하는지 확인하고, 이후 신경망 연산을 수행하기 위한 기반을 마련한다.

GPU 실행(GPU Execution)은 선택된 가속기에 텐서를 명시적으로 할당하여 검증해야 한다. 예를 들어, torch.randn(128, 128, device="cuda")는 쿠다 장치를 사용할 수 있는 경우 해당 장치에 직접 텐서를 생성한다. GPU에 상주하는 텐서(GPU-Resident Tensor)를 사용하여 행렬 곱셈을 수행하면 메모리 할당(Memory Allocation), 커널 실행(Kernel Execution), 가속기 런타임 초기화가 설치된 환경에서 함께 정상적으로 작동하는지 확인할 수 있다.

자동 미분(Automatic Differentiation) 역시 설치 검증 과정에 포함되어야 한다. requires_grad=True로 생성된 텐서는 미분 가능한 수학적 연산(Differentiable Mathematical Operation)에 참여할 수 있으며, 이후 backward()를 실행하면 기울기(Gradient)가 계산된다. 계산 결과인 grad 속성(Attribute)을 확인하면 파이토치가 연산 그래프(Computation Graph)를 구성하고 탐색할 수 있는지 검증할 수 있으며, 이는 기울기 기반 신경망 최적화(Gradient-Based Neural Network Optimization)의 필수 전제 조건이다.

최소 신경망 학습 테스트(Minimal Neural Network Training Test)는 개별적인 수학적 연산을 넘어 검증 범위를 확장한다. 개발자는 소규모 torch.nn.Linear 모델을 구성하고, 합성 입력 및 목표 텐서(Synthetic Input and Target Tensor)를 생성하며, torch.nn.MSELoss를 사용하여 손실(Loss)을 계산하고, 최적화기(Optimizer)를 통해 모델 매개변수(Model Parameter)를 갱신할 수 있다. 순전파(Forward Propagation), 역전파(Backward Propagation), 매개변수 갱신(Parameter Update)이 성공적으로 실행되면 기본적인 학습 파이프라인이 정상적으로 작동하고 있음을 확인할 수 있다.

검증 절차에서는 모델 매개변수와 입력 텐서(Input Tensor)가 호환되는 연산 장치(Computational Device)에 위치하는지 확인해야 한다. 파이토치는 일반적으로 동일한 연산에 참여하는 텐서들이 호환되는 장치에 위치하도록 요구한다. to(device) 메서드(Method)를 통해 모델과 데이터를 명시적으로 이동시키면 장치 불일치 오류(Device Mismatch Error)를 방지하고, 이후 학습 워크플로를 위한 일관된 하드웨어 관리 방식(Hardware Management Practice)을 확립할 수 있다.

메모리 가용성(Memory Availability)은 또 다른 중요한 환경적 고려 사항이다. GPU 메모리 용량(GPU Memory Capacity)은 구현 가능한 모델 크기(Model Size), 입력 해상도(Input Resolution), 배치 크기(Batch Size), 수치 정밀도 구성(Numerical Precision Configuration)에 영향을 미친다. 파이토치는 torch.cuda.memory_allocated(), torch.cuda.memory_reserved(), torch.cuda.get_device_properties()와 같은 메모리 검사 함수(Memory Inspection Function)를 제공한다. 이러한 함수는 실제 텐서 할당에 사용되는 메모리와 캐싱 할당자(Caching Allocator)가 예약한 메모리를 구분하는 데 도움을 준다.

설치 검증에는 예비 연산 성능 측정(Preliminary Computational Performance Measurement)도 포함될 수 있다. 간단한 행렬 곱셈 벤치마크(Matrix Multiplication Benchmark)는 CPU 및 GPU의 실행 능력에 대한 초기 지표를 제공할 수 있다. GPU 연산은 일반적으로 비동기적(Asynchronous)이므로 정확한 실행 시간 측정(Timing)을 위해서는 적절한 동기화(Synchronization)와 준비 반복 실행(Warm-Up Iteration)이 필요하다. 이러한 측정은 모델 학습 성능에 대한 종합적인 평가보다는 예비 기준선(Preliminary Baseline)을 확립하는 역할을 수행한다.

추가적인 인공지능 라이브러리를 도입할 때마다 의존성 호환성(Dependency Compatibility)을 검토해야 한다. 넘파이(NumPy), 판다스(pandas), 오픈CV(OpenCV), 토치메트릭스(TorchMetrics), 도메인 특화 모델 라이브러리(Domain-Specific Model Library)는 독립적인 버전 요구 사항을 가질 수 있다. python -m pip check 명령어는 명시된 의존성 충돌(Dependency Conflict)을 식별할 수 있지만, 성공적인 의존성 검사가 바이너리 호환성(Binary Compatibility)이나 모든 특수 연산자의 정상적인 실행을 보장하지는 않는다.

주피터 노트북(Jupyter Notebook), 비주얼 스튜디오 코드(Visual Studio Code), 파이참(PyCharm)과 같은 개발 환경은 파이토치가 설치된 동일한 파이썬 인터프리터를 사용해야 한다. 서로 다른 인터프리터가 선택되어 있으면 터미널(Terminal)에서는 패키지가 정상적으로 작동하더라도 노트북에서는 사용할 수 없는 상황이 발생할 수 있다. sys.executable을 통해 실행 파일 경로(Executable Path)를 확인하면 대화형 개발 환경(Interactive Development Environment)과 명령줄 실행 환경(Command-Line Execution Environment) 간의 불일치를 식별하는 데 도움이 된다.

컨테이너 기반 설치(Containerized Installation)는 산업용 인공지능 워크플로(Industrial AI Workflow)와 공유 연산 인프라(Shared Computational Infrastructure)에 추가적인 이점을 제공한다. 도커 이미지(Docker Image)는 파이썬, 파이토치, 가속기 런타임 의존성, 프로젝트 특화 라이브러리를 하나의 환경으로 캡슐화(Encapsulation)할 수 있다. 그러나 GPU 지원 컨테이너(GPU-Enabled Container)는 여전히 호환되는 호스트 드라이버(Host Driver)와 적절한 장치 접근 권한(Device Access)에 의존한다. 컨테이너화(Containerization)는 하드웨어 호환성 요구 사항을 제거하지 않으면서 환경 이식성(Environment Portability)을 향상시킨다.

재현성(Reproducibility)을 확보하려면 검증된 소프트웨어 및 하드웨어 구성(Software and Hardware Configuration)을 문서화해야 한다. 관련 정보에는 운영체제, 파이썬 버전, 파이토치 버전, 가속기 백엔드, 장치 모델(Device Model), 드라이버 버전, 설치된 의존성이 포함된다. 환경 명세(Environment Specification)는 요구 사항 파일(Requirements File), 의존성 잠금 파일(Dependency Lockfile), 콘다 환경 정의(Conda Environment Definition), 프로젝트 소스 코드와 함께 관리되는 컨테이너 이미지 구성(Container Image Configuration)을 통해 보존할 수 있다.

초기 환경 준비 과정에서는 난수 시드 구성(Random Seed Configuration)과 결정론적 실행 설정(Deterministic Execution Setting)도 고려해야 한다. 설치 검증 자체에 완전한 실험 재현성이 요구되는 것은 아니지만, 일관된 난수 생성(Random Number Generation) 방식을 확립하면 이후 디버깅(Debugging)과 실험 비교(Experiment Comparison)가 간소화된다. 개발자는 동일한 시드를 사용하더라도 서로 다른 하드웨어 아키텍처(Hardware Architecture), 파이토치 릴리스, 연산 백엔드에서 동일한 수치적 결과(Numerical Result)가 반드시 보장되는 것은 아니라는 점을 인식해야 한다.

자동화된 설치 검증 스크립트(Automated Installation Verification Script)는 환경 검사(Environment Inspection), 장치 감지(Device Detection), 텐서 연산, 기울기 계산(Gradient Calculation), 최소 학습(Minimal Training)을 반복 가능한 하나의 진단 절차(Diagnostic Procedure)로 통합할 수 있다. 스크립트는 성공한 검증 항목을 보고하고, 실패를 식별하며, 적절한 실행 상태(Execution Status)를 반환해야 한다. 이러한 절차를 지속적 통합(Continuous Integration, CI) 및 학습 인프라(Training Infrastructure)에 통합하면 많은 연산 자원과 비용이 필요한 실험을 시작하기 전에 환경 구성 문제를 감지할 수 있다.

궁극적으로 파이토치 설치 및 검증은 전체 프레임워크 기반 학습 워크플로(Framework-Based Training Workflow)를 위한 기술적 기반(Technical Foundation)을 확립한다. 검증된 환경은 개발자가 텐서 조작(Tensor Manipulation), 자동 미분, 데이터세트 구성(Dataset Construction), 모델 정의(Model Definition), 학습 루프(Training Loop), 체크포인트 관리(Checkpoint Management), 혼합 정밀도(Mixed Precision), 평가(Evaluation), 배포(Deployment) 단계로 안정적으로 진행할 수 있도록 한다. 체계적인 검증(Systematic Verification)은 엔지니어링 불확실성(Engineering Uncertainty)을 감소시키고, 다양한 연산 환경에서 신뢰성과 재현성을 갖춘 인공지능 개발을 지원한다.

## 03.02 Tensor Module and Autograd [w/Code]

![](images/image3.png){width="7.268055555555556in" height="7.268055555555556in"}

텐서(Tensor), 신경망 모듈(Neural Network Module), 자동 미분(Automatic Differentiation)은 파이토치(PyTorch)의 핵심 연산 구성 요소를 형성한다. 이들은 수치 데이터(Numerical Data)를 표현하고, 학습 가능한 모델(Trainable Model)을 구성하며, 최적화(Optimization)에 필요한 기울기(Gradient)를 계산하는 메커니즘을 제공한다. 데이터세트 파이프라인(Dataset Pipeline), 모델 아키텍처(Model Architecture), 학습 루프(Training Loop), 검증 절차(Validation Procedure), 고급 가속 기법(Advanced Acceleration Technique)을 구현하기 전에 이러한 구성 요소 간의 상호작용을 이해하는 것이 필수적이다.

텐서는 스칼라(Scalar), 벡터(Vector), 행렬(Matrix)을 일반화한 다차원 수치 데이터 구조(Multidimensional Numerical Data Structure)이다. 파이토치에서 텐서는 입력 샘플(Input Sample), 모델 매개변수(Model Parameter), 중간 활성화 값(Intermediate Activation), 예측 결과(Prediction Result), 기울기를 표현한다. 일반적인 수치 배열(Numerical Array)과 달리 파이토치 텐서는 지원되는 다양한 연산 장치(Computational Device)에서 연산을 실행하고 자동 미분에 참여할 수 있으므로 딥러닝 워크플로(Deep Learning Workflow)에 적합하다.

텐서 생성(Tensor Creation)은 torch.tensor(), torch.zeros(), torch.ones(), torch.rand(), torch.randn()을 포함한 여러 인터페이스(Interface)를 통해 수행할 수 있다. 이러한 함수는 기존 수치 데이터로부터 텐서를 구성하거나 사전에 정의된 값과 확률 분포(Probability Distribution)를 사용하여 새로운 텐서를 초기화할 수 있도록 한다. 적절한 초기화(Initialization) 방식은 의도한 연산 역할, 수치적 요구 사항(Numerical Requirement), 모델 아키텍처의 특성에 따라 결정된다.

모든 파이토치 텐서는 연산 특성(Computational Property)을 설명하는 속성(Attribute)을 가진다. shape 속성은 텐서의 차원(Dimension)을 식별하고, dtype은 수치 데이터 유형(Numerical Data Type)을 지정하며, device는 연산이 수행되는 장치의 위치를 나타낸다. ndim과 requires_grad와 같은 추가 속성은 차원 수(Dimensionality)와 미분 동작(Differentiation Behavior)에 대한 정보를 제공한다. 이러한 속성은 텐서 연산을 제어하는 연산 제약 조건(Operational Constraint)을 확립한다.

텐서의 차원 구조(Tensor Dimensionality)는 신경망 엔지니어링(Neural Network Engineering)에서 중요한 역할을 수행한다. 이미지 데이터세트(Image Dataset)는 일반적으로 배치 크기(Batch Size), 채널(Channel), 높이(Height), 너비(Width)에 따라 구성된 4차원 텐서(Four-Dimensional Tensor)를 사용한다. 순차 데이터세트(Sequential Dataset)는 배치 크기, 시퀀스 길이(Sequence Length), 특징 크기(Feature Size)를 나타내는 차원을 사용할 수 있다. 학습 파이프라인 전체에서 일관된 차원 규칙(Dimensional Convention)을 유지하면 형태 불일치 오류(Shape Mismatch Error)를 방지하고 신뢰할 수 있는 모델 통합(Model Integration)을 지원할 수 있다.

텐서 조작(Tensor Manipulation)은 적절한 변환을 적용할 경우 개발자가 근본적인 의미를 변경하지 않고 수치 표현(Numerical Representation)을 재구성할 수 있도록 한다. reshape(), view(), transpose(), permute(), squeeze(), unsqueeze()와 같은 연산은 텐서의 차원 또는 차원 배열을 변경한다. 개발자는 이러한 연산이 메모리 배치(Memory Layout), 차원 순서(Dimensional Ordering), 후속 신경망 계층(Neural Network Layer)과의 호환성에 어떠한 영향을 미치는지 이해해야 한다.

파이토치는 기존 저장 공간(Storage)을 공유하는 텐서 연산과 새로운 메모리를 할당하는 연산을 구분한다. 예를 들어, view()는 호환되는 메모리 배치를 요구하지만 reshape()는 뷰(View) 또는 복사된 텐서(Copied Tensor)를 반환할 수 있다. contiguous() 메서드는 필요한 경우 연속적인 메모리 표현(Contiguous Memory Representation)을 제공할 수 있다. 이러한 차이를 이해하면 예상하지 못한 데이터 변경, 불필요한 메모리 할당(Memory Allocation), 연산 오버헤드(Computational Overhead)를 방지하는 데 도움이 된다.

브로드캐스팅(Broadcasting)은 서로 다르지만 호환되는 형태를 가진 배열 간에 텐서 연산을 수행할 수 있도록 한다. 파이토치는 추가적인 저장 공간을 반드시 할당하지 않고도 호환되는 차원을 개념적으로 자동 확장한다. 이러한 메커니즘은 특징 정규화(Feature Normalization), 편향 추가(Bias Addition), 원소별 변환(Element-Wise Transformation)과 관련된 연산을 간소화한다. 그러나 브로드캐스팅에 대한 잘못된 가정은 의도하지 않은 출력 차원(Output Dimension)과 발견하기 어려운 수치 오류(Numerical Error)를 발생시킬 수 있다.

텐서 인덱싱(Tensor Indexing)과 슬라이싱(Slicing)은 선택된 원소(Element), 차원, 수치 데이터의 부분집합(Subset)에 접근하기 위한 메커니즘을 제공한다. 기본 슬라이싱(Basic Slicing)은 일반적으로 원본 텐서와 저장 공간을 공유하는 뷰를 생성하는 반면, 고급 인덱싱(Advanced Indexing)은 일반적으로 복사본(Copy)을 생성한다. 개발자는 텐서 값의 수정, 미니배치(Mini-Batch) 준비, 모델 출력(Model Output) 추출, 사용자 정의 전처리(Custom Preprocessing) 및 평가 절차(Evaluation Procedure)를 구현할 때 이러한 차이를 고려해야 한다.

수치 데이터 유형(Numerical Data Type)은 연산 정확도(Computational Accuracy), 메모리 소비량(Memory Consumption), 실행 성능(Execution Performance)에 영향을 미친다. 파이토치는 부동소수점(Floating-Point), 정수(Integer), 불리언(Boolean), 복소수(Complex Number) 텐서 표현을 지원한다. Float32는 일반적인 신경망 학습에 널리 사용되며, float16과 bfloat16은 저정밀도 연산(Reduced-Precision Computation)을 지원한다. 정수 텐서(Integer Tensor)는 학습 파이프라인에서 범주형 레이블(Categorical Label), 토큰 식별자(Token Identifier), 인덱싱 정보(Indexing Information)를 표현하는 데 자주 사용된다.

장치 관리(Device Management)는 텐서 연산이 실행되는 위치를 결정한다. 파이토치 텐서는 CPU, 쿠다 호환 GPU(CUDA-Compatible GPU), 기타 지원되는 가속기(Accelerator)에 위치할 수 있다. to() 메서드는 명시적인 장치 변환(Device Conversion)과 데이터 유형 변환(Data Type Conversion)을 가능하게 한다. 모델과 입력 텐서(Input Tensor)는 일반적으로 연산을 성공적으로 수행하기 위해 호환되는 연산 장치에 위치해야 하므로, 일관된 장치 관리는 이식 가능한 학습 워크플로(Portable Training Workflow)의 기본 요구 사항이다.

torch.nn 모듈은 신경망 아키텍처(Neural Network Architecture)를 구성하기 위한 재사용 가능한 구성 요소(Reusable Component)를 제공한다. 여기에는 선형 계층(Linear Layer), 합성곱 계층(Convolutional Layer), 활성화 함수(Activation Function), 정규화 메커니즘(Normalization Mechanism), 순환 구조(Recurrent Structure), 손실 함수(Loss Function)가 포함된다. 이러한 구성 요소는 일반적으로 사용되는 수학적 연산을 캡슐화(Encapsulation)하고 표준화된 인터페이스(Standardized Interface)를 제공하여 개발자가 모든 수치적 변환을 직접 구현하지 않고도 복잡한 학습 시스템(Learning System)을 구축할 수 있도록 한다.

nn.Module 클래스(Class)는 파이토치에서 신경망 모델을 정의하기 위한 핵심 추상화(Primary Abstraction) 역할을 수행한다. 사용자 정의 아키텍처(Custom Architecture)는 일반적으로 nn.Module을 상속(Inheritance)하고, 생성자(Constructor) 내부에서 구성 요소를 초기화하며, forward() 메서드를 통해 연산 동작(Computational Behavior)을 구현한다. 이러한 구조는 모델 구성(Model Organization)과 실행 논리(Execution Logic)를 분리하고, 모듈화(Modularity), 재사용성(Reusability), 유지보수성(Maintainability)을 갖춘 신경망 구현을 지원한다.

학습 가능한 매개변수(Trainable Parameter)는 torch.nn.Parameter 객체(Object)를 통해 표현된다. 이러한 객체가 nn.Module 인스턴스(Instance)의 속성으로 할당되면 파이토치는 이를 모델 매개변수로 자동 등록한다. 등록된 매개변수(Registered Parameter)는 parameters() 또는 named_parameters()를 통해 접근할 수 있다. 이를 통해 최적화 알고리즘(Optimization Algorithm)은 개발자가 별도의 매개변수 집합(Parameter Collection)을 직접 관리하지 않고도 학습 가능한 가중치(Trainable Weight)를 식별하고 갱신할 수 있다.

모듈은 등록된 버퍼(Registered Buffer)를 통해 학습되지 않는 상태(Non-Trainable State)를 유지할 수도 있다. 버퍼는 기울기 하강법(Gradient Descent)을 통해 직접 최적화되지 않으면서 모델과 함께 관리되어야 하는 수치 정보를 저장하는 데 유용하다. 배치 정규화(Batch Normalization)의 누적 통계량(Running Statistics)이 대표적인 사례이다. 등록된 버퍼는 장치 간 이동(Device Transfer)에 참여하며, 영속적 버퍼(Persistent Buffer)로 설정된 경우 체크포인트 관리(Checkpoint Management)에 사용되는 모델 상태 사전(Model State Dictionary)에 포함된다.

일반적으로 오토그래드(Autograd)라고 불리는 자동 미분은 파이토치가 미분 가능한 텐서 연산(Differentiable Tensor Operation)의 도함수(Derivative)를 자동으로 계산할 수 있도록 한다. 개발자는 모든 신경망 계층의 기울기를 직접 유도하는 대신 지원되는 연산을 사용하여 순방향 연산(Forward Computation)을 정의한다. 파이토치는 관련 연산 관계(Computational Relationship)를 기록하고 이후 미분 규칙(Differentiation Rule)을 적용하여 매개변수 최적화(Parameter Optimization)에 필요한 기울기를 계산한다.

requires_grad 속성은 미분이 활성화되어 있을 때 텐서가 기울기 추적(Gradient Tracking)에 참여할지를 결정한다. 부동소수점 텐서(Floating-Point Tensor)와 복소수 텐서(Complex Tensor)는 requires_grad=True로 구성할 수 있다. 이러한 텐서가 미분 가능한 연산에 참여하면 파이토치는 이후 기울기 계산에 필요한 연산을 기록한다. 이 메커니즘은 개발자가 어떤 수치 변수(Numerical Variable)가 최적화 과정에 기여할 것인지를 제어할 수 있도록 한다.

파이토치는 순방향 실행(Forward Execution) 과정에서 동적 연산 그래프(Dynamic Computation Graph)를 구성한다. 각각의 미분 가능한 연산은 입력과 출력 간의 관계를 확립하고, 실행된 연산 의존성(Computational Dependency)을 표현하는 그래프를 생성한다. 그래프가 동적으로 구성되기 때문에 모델 실행(Model Execution)은 완전히 사전 정의된 정적 연산 구조(Static Computational Structure) 없이도 조건문(Conditional Statement), 반복문(Loop), 입력 의존적 동작(Input-Dependent Behavior)을 포함할 수 있다.

backward() 메서드는 역방향 자동 미분(Reverse-Mode Automatic Differentiation)을 시작한다. 일반적으로 손실 값(Loss Value)에 해당하는 스칼라 목적함수(Scalar Objective)에서 시작하여 파이토치는 연산 그래프를 역순으로 탐색하고 연쇄 법칙(Chain Rule)을 적용하여 기울기를 계산한다. 비스칼라 출력(Non-Scalar Output)의 경우 적절한 기울기 인자(Gradient Argument)를 통해 벡터-야코비안 곱(Vector-Jacobian Product)에 사용되는 벡터를 지정할 수 있으며, 이를 통해 더욱 일반적인 연산 구조의 미분을 수행할 수 있다.

계산된 기울기는 일반적으로 미분을 요구하는 리프 텐서(Leaf Tensor)의 grad 속성에 누적된다. 모델 매개변수는 이러한 텐서의 대표적인 사례이다. 중간 텐서(Intermediate Tensor)는 기본적으로 자신의 기울기를 유지하지 않지만, 필요한 경우 retain_grad()를 사용하여 이러한 동작을 활성화할 수 있다. 리프 텐서와 중간 텐서의 차이를 이해하는 것은 기울기 검사(Gradient Inspection)와 학습 진단(Training Diagnostics)에 중요하다.

기울기 누적(Gradient Accumulation)은 파이토치 오토그래드에서 의도적으로 제공하는 기능이다. 기존 기울기 값을 초기화하지 않으면 반복적인 backward() 호출에 따라 기울기가 누적된다. 따라서 표준 학습 워크플로에서는 새로운 최적화 단계(Optimization Step)의 기울기를 계산하기 전에 optimizer.zero_grad()를 사용한다. 여러 미니배치에 걸쳐 제어된 기울기 누적(Controlled Gradient Accumulation)을 수행하면 가속기 메모리(Accelerator Memory)가 제한된 상황에서도 더 큰 유효 배치 크기(Effective Batch Size)를 모사할 수 있다.

기울기 추적은 역방향 실행(Backward Execution)이 순방향 연산에서 생성된 중간 값(Intermediate Value)에 의존할 수 있기 때문에 추가적인 연산 및 메모리 요구 사항을 발생시킨다. 평가(Evaluation)와 추론(Inference) 과정에서는 일반적으로 기울기가 필요하지 않다. torch.no_grad() 컨텍스트 관리자(Context Manager)는 기울기 기록(Gradient Recording)을 비활성화하며, torch.inference_mode()는 자동 미분이 필요하지 않은 작업 부하(Workload)에 대해 추가적인 최적화와 제약 사항을 제공한다.

detach() 메서드는 기본 저장 공간(Underlying Storage)을 공유하면서 현재 미분 그래프(Differentiation Graph)로부터 분리된 텐서를 생성한다. 이 연산은 중간 예측 결과(Intermediate Prediction)를 기록하거나, 결과를 외부 수치 처리 워크플로(External Numerical Processing Workflow)로 전달하거나, 선택된 연산 분기(Computational Branch)를 통한 기울기 전파(Gradient Propagation)를 방지하는 데 유용하다. 개발자는 분리된 텐서(Detached Tensor)를 수정할 때 공유 저장 공간(Shared Storage)을 고려하여 의도하지 않은 변경을 방지해야 한다.

제자리 텐서 연산(In-Place Tensor Operation)은 독립적인 출력 텐서(Output Tensor)를 생성하는 대신 기존 텐서 값을 직접 수정한다. 이러한 연산은 메모리 할당을 감소시킬 수 있지만, 역방향 실행 과정에서 이전에 저장된 값이 필요한 경우 자동 미분을 방해할 수 있다. 파이토치는 내부 버전 추적(Internal Version Tracking)을 통해 호환되지 않는 여러 수정 작업을 감지하지만, 불필요한 제자리 연산(In-Place Operation)을 피하는 것이 일반적으로 모델 개발과 디버깅(Debugging)을 간소화한다.

자동 미분은 신경망 최적화(Neural Network Optimization)와 긴밀하게 통합되어 있다. 일반적인 학습 반복(Training Iteration) 과정에서 입력 텐서는 nn.Module 인스턴스를 통해 처리되고, 예측값(Prediction)은 손실 함수를 통해 목표값(Target Value)과 비교되며, backward()는 매개변수 기울기(Parameter Gradient)를 계산한다. 이후 최적화기(Optimizer)는 선택된 최적화 알고리즘, 학습률(Learning Rate), 관련 구성(Configuration)에 따라 등록된 매개변수를 갱신한다.

모델 실행 동작(Model Execution Behavior)은 train()과 eval() 메서드를 통해서도 제어된다. 이러한 메서드는 드롭아웃(Dropout)과 배치 정규화와 같은 모듈의 동작 모드(Operating Mode)를 변경한다. 그러나 평가 모드(Evaluation Mode)가 기울기 추적을 자동으로 비활성화하는 것은 아니다. 따라서 신뢰할 수 있는 검증 및 추론 워크플로(Validation and Inference Workflow)는 올바른 동작과 효율적인 실행을 보장하기 위해 적절한 모델 모드 선택(Model Mode Selection)과 명시적인 기울기 관리(Explicit Gradient Management)를 결합해야 한다.

파이토치는 고급 연산 요구 사항(Advanced Computational Requirement)을 위한 추가적인 미분 인터페이스(Differentiation Interface)를 제공한다. torch.autograd.grad() 함수는 일반적으로 매개변수의 grad 속성에 기울기를 누적하지 않고 지정된 입력에 대한 기울기를 반환한다. create_graph=True를 통해 고차 미분(Higher-Order Differentiation)을 활성화할 수 있으며, 이를 통해 메타 학습(Meta-Learning), 과학 컴퓨팅(Scientific Computing), 기울기 페널티(Gradient Penalty), 최적화 기반 학습 방법(Optimization-Based Learning Method)과 같은 응용 분야를 지원한다.

기울기 검증(Gradient Verification)은 사용자 정의 모델 개발(Custom Model Development)의 중요한 구성 요소이다. 개발자는 기울기 크기(Gradient Magnitude)를 검사하고, 누락된 기울기(Missing Gradient)를 식별하며, 유한하지 않은 수치 값(Non-Finite Numerical Value)을 감지할 수 있다. torch.autograd.gradcheck() 함수는 적절한 조건에서 해석적 기울기(Analytical Gradient)와 수치적 근사값(Numerical Approximation)을 비교한다. 이러한 검증은 사용자 정의 연산(Custom Operation)과 특수 학습 아키텍처(Specialized Learning Architecture)에서 잘못된 미분 동작을 식별하는 데 도움이 된다.

텐서, 모듈, 오토그래드의 통합(Integration)은 파이토치 학습 파이프라인을 위한 통합 연산 기반(Unified Computational Foundation)을 확립한다. 텐서는 수치 정보를 표현하고, 모듈은 학습 가능한 연산 구조(Trainable Computational Structure)를 구성하며, 오토그래드는 자동 기울기 계산(Automatic Gradient Calculation)을 제공한다. 이러한 구성 요소를 충분히 이해하면 개발자는 신뢰할 수 있는 데이터 파이프라인(Data Pipeline), 사용자 정의 아키텍처, 최적화 루프(Optimization Loop), 평가 절차, 확장 가능한 인공지능 시스템(Scalable AI System)을 구현할 수 있다.

## 03.03 Dataset and DataLoader [w/Code]

![](images/image4.png){width="7.268055555555556in" height="7.268055555555556in"}

파이토치(PyTorch)의 데이터세트(Dataset)와 데이터 로더(DataLoader) 추상화(Abstraction)는 데이터를 구성하고, 접근하고, 변환하며, 신경망 모델(Neural Network Model)에 전달하기 위한 표준화된 메커니즘을 확립한다. 이러한 구성 요소는 데이터 관리(Data Management)와 모델 구현(Model Implementation)을 분리하면서 원시 데이터 소스(Raw Data Source)를 연산 기반 학습 워크플로(Computational Training Workflow)와 연결한다. 이러한 분리는 인공지능 개발 수명주기(AI Development Lifecycle) 전반에서 모듈화(Modularity), 유지보수성(Maintainability), 확장성(Scalability), 재현성(Reproducibility)을 향상시킨다.

데이터세트 추상화(Dataset Abstraction)는 정의된 인터페이스(Interface)에 따라 접근할 수 있는 샘플 집합(Sample Collection)을 표현한다. 각각의 샘플에는 입력 특징(Input Feature), 목표 레이블(Target Label), 메타데이터(Metadata), 학습 작업(Learning Task)에 필요한 추가 정보가 포함될 수 있다. 파이토치는 일반적인 응용 분야를 위한 내장 데이터세트(Built-In Dataset)를 제공하는 동시에 개발자가 특수 데이터 형식(Specialized Data Format)과 산업적 요구 사항(Industrial Requirement)을 수용하는 사용자 정의 데이터세트(Custom Dataset)를 구현할 수 있도록 한다.

파이토치는 맵 스타일 데이터세트(Map-Style Dataset)와 반복 가능 스타일 데이터세트(Iterable-Style Dataset)를 구분한다. 맵 스타일 데이터세트는 개별 샘플에 대한 인덱스 기반 접근(Indexed Access)을 지원하므로 이미지 저장소(Image Repository), 구조화된 테이블(Structured Table), 주석이 포함된 텍스트 말뭉치(Annotated Text Corpus)와 같은 유한한 데이터 집합에 적합하다. 반복 가능 스타일 데이터세트는 반복자(Iterator)를 통해 순차적 접근(Sequential Access)을 제공하며, 스트리밍 데이터(Streaming Data), 연속적인 센서 측정값(Continuous Sensor Measurement), 대규모 원격 데이터 소스(Large-Scale Remote Data Source)에 특히 유용하다.

사용자 정의 맵 스타일 데이터세트는 일반적으로 torch.utils.data.Dataset을 상속(Inheritance)하고 **len**() 및 **getitem**() 메서드(Method)를 정의하여 구현한다. **len**() 메서드는 사용 가능한 샘플의 개수를 반환하며, **getitem**() 메서드는 지정된 인덱스(Index)에 해당하는 샘플을 가져온다. 이러한 인터페이스는 학습 파이프라인(Training Pipeline)이 기반 저장 구조(Underlying Storage Structure)와 독립적으로 데이터에 접근할 수 있도록 한다.

사용자 정의 데이터세트의 생성자(Constructor)는 일반적으로 파일 경로(File Path), 주석(Annotation), 구성 매개변수(Configuration Parameter), 변환 함수(Transformation Function)를 초기화한다. 개발자는 초기화 과정에서 모든 샘플을 메모리에 적재하는 대신 개별 데이터 항목에 대한 참조(Reference)를 유지하고 필요한 시점에 해당 데이터를 가져올 수 있다. 이러한 지연 로딩 전략(Lazy Loading Strategy)은 초기 메모리 소비량(Initial Memory Consumption)을 감소시키고, 사용 가능한 시스템 메모리(System Memory) 용량을 초과하는 데이터세트도 효율적으로 처리할 수 있도록 한다.

**getitem**() 메서드는 샘플 검색 및 준비 절차(Sample Retrieval and Preparation Procedure)를 정의한다. 이미지 분류 데이터세트(Image Classification Dataset)의 경우 이 메서드는 이미지 파일을 읽고, 내용을 디코딩(Decoding)하며, 전처리 변환(Preprocessing Transformation)을 적용하고, 해당 클래스 레이블(Class Label)을 가져온 후 결과 텐서(Tensor)를 반환할 수 있다. 더욱 복잡한 응용 분야에서는 다중 입력(Multiple Input), 목표값(Target), 경계 상자(Bounding Box), 분할 마스크(Segmentation Mask), 보조 메타데이터(Auxiliary Metadata)를 포함하는 사전(Dictionary)을 반환할 수 있다.

데이터 변환(Data Transformation)은 원시 샘플(Raw Sample)을 신경망 연산에 적합한 표현(Representation)으로 변환하기 위한 체계적인 메커니즘을 제공한다. 일반적인 변환에는 이미지 크기 조정(Image Resizing), 정규화(Normalization), 수치 스케일링(Numerical Scaling), 토큰화(Tokenization), 텐서 변환(Tensor Conversion)이 포함된다. 이러한 연산은 예상되는 모델 입력 차원(Model Input Dimension) 및 수치 데이터 유형(Numerical Data Type)과의 호환성을 보장하면서 입력 데이터와 목표 주석(Target Annotation) 간의 의미적 관계(Semantic Relationship)를 보존해야 한다.

데이터 증강(Data Augmentation)은 학습 샘플에 제어된 변형(Controlled Variation)을 도입하여 변환 파이프라인(Transformation Pipeline)을 확장한다. 이미지 증강(Image Augmentation)에는 수평 반전(Horizontal Flipping), 자르기(Cropping), 회전(Rotation), 색상 조정(Color Adjustment)이 포함될 수 있으며, 텍스트 및 시계열(Time-Series) 응용 분야에는 도메인 특화 전략(Domain-Specific Strategy)이 필요하다. 무작위 증강(Random Augmentation)은 일반적으로 학습 데이터세트에만 적용하며, 검증 및 테스트 데이터세트는 의미 있는 성능 비교(Performance Comparison)를 지원하기 위해 일관된 전처리를 사용해야 한다.

데이터세트 분할(Dataset Partitioning)은 사용 가능한 샘플을 학습(Training), 검증(Validation), 테스트(Test) 부분집합(Subset)으로 분리한다. 파이토치는 무작위 분할(Randomized Partition)을 생성하기 위한 random_split()과 같은 유틸리티(Utility)를 제공하지만, 특수한 응용 분야에서는 계층화 분할(Stratified Splitting), 그룹 기반 분할(Grouped Splitting), 시간순 분할(Chronological Splitting)이 필요할 수 있다. 특히 여러 샘플이 동일한 대상, 생산 배치(Production Batch), 기록 세션(Recording Session), 물리적 환경(Physical Environment)에서 생성되는 경우 부분집합 간의 데이터 누출(Data Leakage)을 방지해야 한다.

torch.utils.data.DataLoader를 통해 제공되는 데이터 로더 추상화(DataLoader Abstraction)는 데이터세트를 반복 가능한 샘플 또는 미니배치(Mini-Batch) 시퀀스(Sequence)로 변환한다. 데이터 로더는 샘플 검색(Sample Retrieval), 배치 구성(Batching), 샘플링 순서(Sampling Order), 다중 프로세싱(Multiprocessing), 선택적인 메모리 고정(Memory Pinning)을 관리한다. 이러한 책임을 캡슐화(Encapsulation)함으로써 데이터 로더는 학습 루프(Training Loop)가 순방향 연산(Forward Computation), 손실 계산(Loss Calculation), 기울기 전파(Gradient Propagation), 매개변수 최적화(Parameter Optimization)에 집중할 수 있도록 한다.

배치 크기(Batch Size)는 학습 과정에서 하나의 미니배치로 그룹화되는 샘플의 개수를 결정한다. 더 큰 배치는 가속기 활용률(Accelerator Utilization)과 연산 처리량(Computational Throughput)을 향상시킬 수 있지만 추가적인 메모리를 요구한다. 더 작은 배치는 메모리 소비량(Memory Consumption)을 감소시키지만 기울기 추정값(Gradient Estimate)에 더 큰 변동성(Variability)을 발생시킬 수 있다. 적절한 배치 크기를 선택하려면 모델 복잡도(Model Complexity), 입력 차원(Input Dimension), 하드웨어 용량(Hardware Capacity), 최적화 특성(Optimization Characteristic) 간의 균형을 고려해야 한다.

셔플링(Shuffling)은 학습 샘플이 모델에 제공되는 순서를 변경한다. 일반적인 맵 스타일 학습 데이터세트에서 shuffle=True를 활성화하면 원래의 샘플 순서에 대한 의존성을 감소시키고 연속적인 미니배치 간에 바람직하지 않은 상관관계(Correlation)가 형성되는 것을 방지하는 데 도움이 된다. 검증 및 테스트 데이터 로더는 일반적으로 예측 추적(Prediction Tracking), 오류 분석(Error Analysis), 재현 가능한 평가(Reproducible Evaluation)를 간소화하기 위해 안정적인 데이터 순서를 유지한다.

샘플링 메커니즘(Sampling Mechanism)은 데이터세트 원소가 선택되는 방식에 대한 추가적인 제어 기능을 제공한다. 파이토치는 순차 샘플링(Sequential Sampling), 무작위 샘플링(Random Sampling), 가중 무작위 샘플링(Weighted Random Sampling), 분산 샘플링(Distributed Sampling)을 지원한다. WeightedRandomSampler는 과소 대표 범주(Underrepresented Category)의 샘플링 빈도(Sampling Frequency)를 증가시킬 수 있으며, 사용자 정의 샘플러(Custom Sampler)는 작업 특화 선택 전략(Task-Specific Selection Strategy)을 구현할 수 있다. 샘플링 방식은 의도한 학습 및 평가 목적(Evaluation Objective)과 일관성을 유지해야 한다.

배치 결합 함수(Collation Function)는 개별 샘플이 하나의 배치로 결합되는 방식을 결정한다. 기본 배치 결합 메커니즘(Default Collation Mechanism)은 적절한 배치 표현(Batched Representation)을 구성하여 호환되는 텐서, 수치 값(Numerical Value), 매핑(Mapping), 시퀀스를 처리한다. 그러나 가변적인 차원(Variable Dimension), 서로 다른 시퀀스 길이(Sequence Length), 다양한 개수의 객체 주석(Object Annotation)을 가진 샘플은 구조적 정보(Structural Information)를 보존하기 위해 사용자 정의 collate_fn을 필요로 하는 경우가 많다.

가변 길이 데이터(Variable-Length Data)는 배치 구성(Batch Construction)에 추가적인 고려 사항을 발생시킨다. 자연어 처리 파이프라인(Natural Language Processing Pipeline)은 미니배치 내부의 시퀀스 길이를 정렬하기 위해 패딩(Padding)을 자주 사용하며, 객체 검출 파이프라인(Object Detection Pipeline)은 각 이미지의 경계 상자와 레이블을 별도의 집합으로 유지할 수 있다. 사용자 정의 배치 결합(Custom Collation)은 불필요한 패딩을 도입하거나 목표 데이터의 의미(Target Semantics)를 변경하지 않으면서 모델 아키텍처(Model Architecture)와 호환되는 표현을 제공해야 한다.

num_workers 매개변수는 데이터 로딩(Data Loading)에 사용되는 하위 프로세스(Subprocess)의 개수를 제어한다. num_workers=0으로 설정하면 메인 프로세스(Main Process) 내부에서 데이터 검색을 수행하므로 디버깅(Debugging)과 초기 검증(Initial Verification)이 간소화된다. 작업자(Worker)의 개수를 증가시키면 샘플 준비와 모델 연산을 중첩하여 처리량(Throughput)을 향상시킬 수 있지만, 과도한 다중 프로세싱은 메모리 사용량(Memory Usage), 동기화 오버헤드(Synchronization Overhead), 저장장치 경합(Storage Contention)을 증가시킬 수 있다.

다중 프로세싱 동작(Multiprocessing Behavior)은 운영체제(Operating System)와 프로세스 초기화 메커니즘(Process Initialization Mechanism)에 따라 달라진다. 스폰 기반 다중 프로세싱(Spawn-Based Multiprocessing)을 사용하는 플랫폼에서는 데이터세트 정의와 작업자 관련 함수가 직렬화(Serialization)와 호환되어야 한다. 학습 스크립트(Training Script)는 필요한 경우 적절한 메인 진입점 보호 구문(Main Entry-Point Guard)을 사용해야 한다. 또한 개발자는 파일 핸들(File Handle), 데이터베이스 연결(Database Connection), 외부 자원(External Resource)이 작업자 프로세스 내부에서 안전하게 초기화되도록 해야 한다.

고정 메모리(Pinned Memory)는 호스트 메모리(Host Memory)와 쿠다 지원 GPU(CUDA-Enabled GPU) 간의 데이터 전송 효율(Data Transfer Efficiency)을 향상시킬 수 있다. pin_memory=True를 활성화하면 데이터 로더가 지원되는 배치 텐서를 페이지 잠금 호스트 메모리(Page-Locked Host Memory)에 준비할 수 있다. 적절한 비차단 장치 전송(Non-Blocking Device Transfer)과 결합하면 하드웨어 기능(Hardware Capability)과 파이프라인 스케줄링(Pipeline Scheduling)에 따라 전송 오버헤드(Transfer Overhead)를 감소시키고 데이터 이동과 연산의 중첩 실행(Overlapping Execution)을 지원할 수 있다.

프리페칭(Prefetching)은 학습 루프가 다음 배치를 요청하기 전에 데이터 로딩 작업자가 해당 배치를 미리 준비할 수 있도록 한다. prefetch_factor 매개변수는 다중 프로세싱이 활성화되었을 때 각 작업자가 사전에 로딩하는 배치의 개수를 제어한다. 적절한 프리페칭은 가속기 유휴 시간(Accelerator Idle Time)을 감소시키지만, 지나치게 공격적인 구성은 전체 학습 처리량(Training Throughput)의 의미 있는 개선 없이 호스트 메모리 소비량을 증가시킬 수 있다.

영속적 작업자(Persistent Worker)는 데이터 로딩 오버헤드(Data Loading Overhead)를 감소시키기 위한 또 다른 메커니즘을 제공한다. 다중 프로세싱과 함께 persistent_workers=True를 활성화하면 데이터세트에 대한 한 번의 반복 처리가 완료된 이후에도 작업자 프로세스(Worker Process)가 활성 상태를 유지한다. 이는 학습 에포크(Training Epoch)마다 반복되는 초기화 비용(Initialization Cost)을 감소시킬 수 있으며, 특히 데이터세트 준비 과정에 많은 비용이 필요한 자원 초기화(Resource Initialization)가 포함되는 경우 유용하다. 그러나 영속적 작업자는 관련 메모리와 내부 데이터세트 상태(Internal Dataset State)도 지속적으로 유지한다.

drop_last 매개변수는 데이터세트 크기(Dataset Size)가 배치 크기로 나누어떨어지지 않을 때 불완전한 마지막 미니배치(Incomplete Final Mini-Batch)를 폐기할 것인지를 결정한다. 불완전한 배치를 폐기하면 일관된 배치 차원(Batch Dimension)을 요구하는 학습 구성을 간소화할 수 있다. 그러나 검증 및 테스트 워크플로에서는 불완전한 평가 범위(Evaluation Coverage)와 잠재적으로 편향된 성능 측정(Biased Performance Measurement)을 방지하기 위해 일반적으로 사용 가능한 모든 샘플을 유지해야 한다.

재현 가능한 데이터 로딩(Reproducible Data Loading)은 난수 생성(Random Number Generation)에 대한 조정된 관리를 요구한다. 파이토치 난수 생성기(PyTorch Generator)는 무작위 샘플링을 제어할 수 있으며, 작업자 초기화 함수(Worker Initialization Function)는 외부 수치 연산 라이브러리(Numerical Library)와 증강 메커니즘(Augmentation Mechanism)의 난수 시드(Random Seed)를 구성할 수 있다. 개발자는 정확한 재현성이 소프트웨어 및 하드웨어 환경에 따라 달라질 수 있음을 인식하면서 데이터세트 분할, 샘플링 구성(Sampling Configuration), 변환 매개변수(Transformation Parameter)를 문서화해야 한다.

IterableDataset은 인덱스 기반 접근을 통해 효율적으로 표현할 수 없는 작업 부하(Workload)를 위한 대체 접근 방식(Alternative Approach)을 제공한다. 개발자는 **iter**() 메서드를 구현하여 스트리밍 데이터 소스(Streaming Data Source) 또는 동적으로 생성되는 데이터 소스(Dynamically Generated Data Source)로부터 샘플을 순차적으로 생성한다. 여러 작업자가 활성화된 경우 반복 가능 데이터세트는 중복 샘플(Duplicate Sample)과 작업자 프로세스 간의 의도하지 않은 데이터 중첩(Data Overlap)을 방지하기 위해 데이터 스트림(Data Stream)을 적절하게 분할해야 한다.

분산 학습(Distributed Training)은 여러 연산 프로세스(Computational Process)에 걸친 데이터 분할에 추가적인 요구 사항을 발생시킨다. DistributedSampler는 조정된 샘플링 동작(Coordinated Sampling Behavior)을 유지하면서 맵 스타일 데이터세트의 서로 다른 부분을 참여 프로세스(Participating Process)에 할당할 수 있다. 각 학습 에포크 이전에 set_epoch()를 호출하면 에포크 의존적 셔플링(Epoch-Dependent Shuffling)이 가능해진다. 분산 작업자(Distributed Worker) 전체에서 평가 지표(Evaluation Metric)를 계산할 때는 데이터세트 패딩(Dataset Padding) 또는 샘플 폐기(Sample Dropping)를 고려해야 한다.

전체 규모의 학습(Full-Scale Training)을 시작하기 전에 데이터 로더의 출력(DataLoader Output)을 검증해야 한다. 개발자는 대표 배치(Representative Batch)를 검사하여 텐서 형태(Tensor Shape), 수치 데이터 유형, 레이블 범위(Label Range), 샘플 개수(Sample Count), 변환 동작(Transformation Behavior)을 확인해야 한다. 이미지 샘플에 대한 시각적 검사(Visual Inspection) 또는 디코딩된 텍스트(Decoded Text)에 대한 검토는 자동화된 형태 검사(Automated Shape Check)로 발견하지 못할 수 있는 주석 불일치(Annotation Mismatch), 손상된 입력(Corrupted Input), 잘못된 정규화(Incorrect Normalization), 기타 문제를 식별할 수 있다.

데이터 파이프라인 성능(Data Pipeline Performance)은 모델 정확도(Model Accuracy)와 독립적으로 평가해야 한다. 관련 측정 항목에는 샘플 검색 지연 시간(Sample Retrieval Latency), 배치 준비 시간(Batch Preparation Time), CPU 활용률(CPU Utilization), 호스트 메모리 소비량(Host Memory Consumption), 저장장치 처리량(Storage Throughput), 가속기 유휴 시간이 포함된다. 이러한 특성을 프로파일링(Profiling)하면 학습 성능(Training Performance)이 데이터 디코딩(Data Decoding), 증강, 저장장치 접근(Storage Access), 호스트-장치 간 전송(Host-to-Device Transfer), 신경망 연산 중 어느 요소에 의해 제한되는지 식별하는 데 도움이 된다.

캐싱 전략(Caching Strategy)은 자주 사용되는 샘플이나 많은 연산 비용이 필요한 전처리 결과(Preprocessing Result)에 대한 반복적인 접근을 개선할 수 있다. 데이터세트 크기와 인프라(Infrastructure)에 따라 캐싱은 시스템 메모리, 로컬 저장장치(Local Storage), 전용 전처리 산출물(Dedicated Preprocessing Artifact)에서 수행될 수 있다. 개발자는 결정론적 전처리(Deterministic Preprocessing)와 무작위 증강(Randomized Augmentation)을 구분해야 한다. 증강된 출력(Augmented Output)을 캐싱하면 여러 학습 에포크에 걸친 샘플 다양성(Sample Diversity)이 의도하지 않게 감소할 수 있기 때문이다.

견고한 데이터세트 구현(Robust Dataset Implementation)은 적절한 검증(Validation)과 오류 처리(Error Handling)를 포함해야 한다. 누락된 파일(Missing File), 손상된 샘플(Corrupted Sample), 유효하지 않은 레이블(Invalid Label), 호환되지 않는 차원(Incompatible Dimension), 불완전한 메타데이터(Incomplete Metadata)를 체계적으로 감지하고 보고해야 한다. 문제가 있는 샘플을 별도의 기록 없이 건너뛰면 클래스 분포(Class Distribution)가 변경되고 재현성이 저하될 수 있다. 운영 지향적 파이프라인(Production-Oriented Pipeline)은 제외된 샘플(Rejected Sample)과 데이터세트 품질 문제(Dataset Quality Issue)에 대한 투명한 기록을 유지해야 한다.

궁극적으로 데이터세트와 데이터 로더는 데이터 엔지니어링(Data Engineering)과 파이토치 모델 학습(PyTorch Model Training)을 연결하는 운영 기반(Operational Foundation)을 제공한다. 데이터세트는 개별 샘플이 표현되고 검색되는 방식을 정의하며, 데이터 로더는 이러한 샘플이 연산 워크플로(Computational Workflow)에 체계적으로 전달되도록 관리한다. 두 구성 요소의 조화로운 설계(Coordinated Design)는 효율적인 배치 구성(Efficient Batching), 신뢰할 수 있는 전처리(Reliable Preprocessing), 재현 가능한 샘플링(Reproducible Sampling), 확장 가능한 데이터 접근(Scalable Data Access), 유지보수 가능한 종단 간 인공지능 학습 파이프라인(End-to-End AI Training Pipeline)을 구현할 수 있도록 한다.

## 03.04 Model Definition with nn Module [w/Code]

![](images/image5.png){width="7.268055555555556in" height="7.268055555555556in"}

파이토치(PyTorch)의 모델 정의(Model Definition)는 신경망 아키텍처(Neural Network Architecture)를 구축하기 위한 표준화된 기반을 제공하는 nn.Module 추상화(Abstraction)를 중심으로 이루어진다. 이를 통해 개발자는 학습 가능한 매개변수(Trainable Parameter), 연산 계층(Computational Layer), 활성화 함수(Activation Function), 순방향 실행 논리(Forward Execution Logic)를 재사용 가능한 소프트웨어 구성 요소(Reusable Software Component) 내부에 구성할 수 있다. 이러한 접근 방식은 모델 아키텍처, 데이터 준비(Data Preparation), 학습 절차(Training Procedure), 평가 워크플로(Evaluation Workflow) 간의 명확한 분리를 확립한다.

nn.Module 클래스(Class)는 파이토치 신경망의 기본 구성 단위(Fundamental Building Block) 역할을 수행한다. 개별 계층(Individual Layer), 완전한 모델(Complete Model), 특수 연산 구성 요소(Specialized Computational Component)는 모두 모듈(Module)로 표현할 수 있다. 이러한 계층적 설계(Hierarchical Design)는 더 작은 모듈을 결합하여 복잡한 아키텍처를 구축할 수 있도록 하며, 모듈 기반 개발(Modular Development), 아키텍처 실험(Architectural Experimentation), 매개변수 관리(Parameter Management), 대규모 인공지능 시스템으로의 체계적인 통합(Systematic Integration)을 지원한다.

사용자 정의 신경망(Custom Neural Network)은 일반적으로 torch.nn.Module을 상속(Inheritance)하는 파이썬 클래스(Python Class)를 정의하여 구현한다. **init**() 메서드(Method)로 표현되는 생성자(Constructor)는 아키텍처에 필요한 계층과 기타 구성 요소를 초기화한다. super().**init**()을 호출하면 매개변수 등록(Parameter Registration), 하위 모듈 관리(Submodule Management), 장치 변환(Device Conversion), 상태 추적(State Tracking)을 담당하는 내부 모듈 인프라(Internal Module Infrastructure)가 구축된다.

forward() 메서드는 입력 텐서(Input Tensor)가 모델 출력(Model Output)으로 변환되는 방식을 정의한다. 개발자는 아키텍처에 필요한 수학적 연산(Mathematical Operation), 계층 간 상호작용(Layer Interaction), 활성화 함수, 조건부 실행(Conditional Execution)의 순서를 지정한다. 사전에 정의된 정적 그래프(Static Graph)를 요구하는 프레임워크와 달리 파이토치는 순방향 연산(Forward Computation) 내부에서 일반적인 파이썬 제어 흐름(Python Control Flow)을 지원하여 동적 모델 동작(Dynamic Model Behavior)과 입력 의존적 모델 동작(Input-Dependent Model Behavior)에 대한 유연성을 제공한다.

forward() 메서드가 연산 동작(Computational Behavior)을 정의하지만, 일반적으로 모델은 model.forward(x)를 직접 호출하는 대신 model(x)와 같은 호출 가능한 모듈 인터페이스(Callable Module Interface)를 통해 실행해야 한다. 모듈 호출 메커니즘(Module Invocation Mechanism)은 등록된 훅(Registered Hook)을 포함한 추가적인 기능을 관리한다. 표준 호출 규칙(Standard Calling Convention)을 사용하면 디버깅 유틸리티(Debugging Utility), 프로파일링 메커니즘(Profiling Mechanism), 프레임워크 수준의 실행 기능(Framework-Level Execution Feature)과의 호환성을 유지할 수 있다.

선형 계층(Linear Layer)은 모듈 기반 모델 구성(Module-Based Model Construction)의 기본적인 사례를 제공한다. torch.nn.Linear 클래스는 학습 가능한 가중치(Trainable Weight)와 선택적인 편향(Optional Bias)을 사용하여 입력 및 출력 특징 차원(Input and Output Feature Dimension) 간의 아핀 변환(Affine Transformation)을 구현한다. 여러 선형 계층을 비선형 활성화 함수(Nonlinear Activation Function)와 결합하면 분류(Classification), 회귀(Regression), 특징 변환(Feature Transformation), 표현 학습(Representation Learning)에 적합한 다층 퍼셉트론(Multilayer Perceptron)을 구성할 수 있다.

합성곱 계층(Convolutional Layer)은 모듈 기반 아키텍처(Module-Based Architecture)를 공간적으로 구조화된 데이터(Spatially Structured Data)로 확장한다. nn.Conv1d, nn.Conv2d, nn.Conv3d와 같은 구성 요소는 서로 다른 입력 차원(Input Dimensionality)에 대해 합성곱 연산(Convolution Operation)을 수행한다. 합성곱, 활성화(Activation), 정규화(Normalization), 풀링(Pooling) 모듈을 결합하면 컴퓨터 비전(Computer Vision), 신호 처리(Signal Processing), 체적 분석(Volumetric Analysis), 산업용 검사(Industrial Inspection) 응용 분야를 위한 계층적 특징 추출 네트워크(Hierarchical Feature Extraction Network)를 구축할 수 있다.

활성화 함수는 신경망이 복잡한 관계(Complex Relationship)를 근사할 수 있도록 비선형 변환(Nonlinear Transformation)을 도입한다. 파이토치는 nn.ReLU, nn.GELU, nn.Sigmoid, nn.Tanh와 같은 모듈 기반 구현(Module-Based Implementation)뿐만 아니라 이에 대응하는 함수형 인터페이스(Functional Interface)도 제공한다. 활성화 함수의 선택은 아키텍처 요구 사항(Architectural Requirement), 수치적 동작(Numerical Behavior), 기울기 전파 특성(Gradient Propagation Characteristic), 중간 표현(Intermediate Representation)에 대한 의도된 해석을 반영해야 한다.

torch.nn.functional 인터페이스는 모듈 기반 계층을 보완하는 무상태 연산(Stateless Computational Operation)을 제공한다. functional.relu(), functional.softmax(), functional.dropout()과 같은 함수는 순방향 실행(Forward Execution)에 직접 통합할 수 있다. 개발자는 지속적으로 유지되는 학습 가능한 매개변수(Persistent Trainable Parameter) 또는 내부 상태(Internal State)가 필요한 연산과 독립적인 모듈 인스턴스(Module Instance) 없이 함수형 변환(Functional Transformation)으로 표현할 수 있는 연산을 구분해야 한다.

순차적 아키텍처(Sequential Architecture)는 여러 모듈을 순서가 지정된 연산 체인(Ordered Computational Chain)으로 구성하는 nn.Sequential을 사용하여 효율적으로 구현할 수 있다. 각 모듈은 이전 구성 요소의 출력을 받아 다음 구성 요소의 입력을 생성한다. 이러한 컨테이너(Container)는 복잡한 분기(Complex Branching)나 다중 입력(Multiple Input)이 필요하지 않은 단순한 순방향 신경망(Feedforward Network), 합성곱 특징 추출기(Convolutional Feature Extractor), 재사용 가능한 처리 블록(Reusable Processing Block)에 특히 유용하다.

더욱 유연한 아키텍처 구성(Flexible Architectural Organization)은 nn.ModuleList와 nn.ModuleDict를 통해 구현할 수 있다. 이러한 컨테이너는 하위 모듈 집합(Submodule Collection)을 등록하는 동시에 개발자가 forward() 내부에서 실행 방식을 명시적으로 제어할 수 있도록 한다. ModuleList는 인덱스 기반 계층 집합(Indexed Layer Collection)을 지원하며, ModuleDict는 이름 기반 아키텍처 구성 요소 접근(Named Access to Architectural Component)을 제공한다. 두 방식 모두 매개변수 등록을 유지하며 장치 관리(Device Management) 및 직렬화(Serialization)와의 호환성을 보장한다.

매개변수 등록은 nn.Module의 핵심 책임(Central Responsibility)이다. 학습 가능한 계층(Trainable Layer) 또는 nn.Parameter 객체(Object)가 모듈 속성(Module Attribute)으로 적절하게 할당되면 파이토치는 해당 매개변수를 모델 계층 구조(Model Hierarchy)에 자동으로 포함한다. 이를 통해 최적화기(Optimizer)는 model.parameters()를 사용하여 학습 가능한 변수(Trainable Variable)를 식별할 수 있으며, 개발자는 model.named_parameters()를 사용하여 개별 매개변수의 이름과 차원을 검사할 수 있다.

기존 계층이 필요한 수학적 동작(Mathematical Behavior)을 제공하지 않는 경우 nn.Parameter를 사용하여 사용자 정의 학습 가능 매개변수(Custom Trainable Parameter)를 직접 정의할 수 있다. 이러한 접근 방식은 특수 변환(Specialized Transformation), 학습 가능한 스케일링 계수(Learnable Scaling Factor), 어텐션 메커니즘(Attention Mechanism), 실험적 아키텍처 구성 요소(Experimental Architectural Component)를 지원한다. 개발자는 사용자 정의 매개변수가 미분 가능한 순방향 연산(Differentiable Forward Computation)에 참여하고 역방향 실행(Backward Execution) 과정에서 적절한 기울기(Gradient)를 전달받도록 해야 한다.

모델 내부의 모든 수치 구성 요소(Numerical Component)가 기울기 하강법(Gradient Descent)을 통해 최적화되어야 하는 것은 아니다. 등록된 버퍼(Registered Buffer)는 아키텍처에 속하는 비학습 상태(Non-Trainable State)를 유지하기 위한 메커니즘을 제공한다. register_buffer() 메서드는 일반적으로 고정 마스크(Fixed Mask), 정규화 통계량(Normalization Statistics), 위치 표현(Positional Representation)에 사용된다. 등록된 버퍼는 모듈의 장치 이동(Module Device Transfer)을 따르며, 선택적으로 영속적 모델 직렬화(Persistent Model Serialization)에 포함될 수 있다.

모델 아키텍처는 예상되는 입력 및 출력 텐서 차원(Input and Output Tensor Dimension)을 명시적으로 고려해야 한다. 각 계층은 특징 개수(Feature Count), 채널 차원(Channel Dimension), 시퀀스 길이(Sequence Length), 공간적 배열(Spatial Arrangement)에 대한 제약 조건(Constraint)을 부과한다. 개발자는 순방향 연산 전체에서 차원 호환성(Dimensional Compatibility)을 검증해야 하며, 특히 합성곱 계층, 평탄화 연산(Flattening Operation), 순환 모듈(Recurrent Module), 어텐션 메커니즘, 작업 특화 예측 헤드(Task-Specific Prediction Head)를 결합하는 경우 이를 주의 깊게 확인해야 한다.

재사용 가능한 아키텍처 블록(Reusable Architectural Block)은 반복적으로 사용되는 연산 패턴(Computational Pattern)을 캡슐화(Encapsulation)하여 유지보수성(Maintainability)을 향상시킨다. 합성곱 블록(Convolutional Block)은 합성곱, 정규화, 활성화를 결합할 수 있으며, 잔차 블록(Residual Block)은 변환 연산과 지름길 연결(Shortcut Connection)을 통합할 수 있다. 이러한 구조를 독립적인 nn.Module 하위 클래스(Subclass)로 구현하면 중복 코드(Duplicated Code)를 줄이고 개별 구성 요소를 서로 다른 모델에서 테스트하고 수정하며 재사용할 수 있다.

잔차 연결(Residual Connection)은 사용자 정의 순방향 실행(Custom Forward Execution)의 유연성을 보여준다. 잔차 아키텍처(Residual Architecture)는 순차적 계층을 통해서만 텐서를 처리하는 대신 덧셈(Addition)을 통해 변환된 특징(Transformed Feature)과 이전 표현(Earlier Representation)을 결합한다. 이러한 연결은 심층 신경망(Deep Neural Network)에서 기울기 전파(Gradient Propagation)를 개선할 수 있다. 이를 구현할 때는 텐서 차원을 신중하게 정렬해야 하며, 특히 특징 채널(Feature Channel)이나 공간 해상도(Spatial Resolution)가 변경되는 경우 더욱 주의해야 한다.

다중 분기 아키텍처(Multi-Branch Architecture)는 모델 정의를 단일 연산 경로(Single Computational Pathway) 이상으로 확장한다. 신경망은 이미지(Image), 텍스트(Text), 센서 측정값(Sensor Measurement), 구조화된 특징(Structured Feature)을 별도의 모듈을 통해 처리한 후 각각의 표현을 결합할 수 있다. 파이토치는 명시적인 순방향 논리(Explicit Forward Logic)를 통해 이러한 아키텍처를 지원하며, 개발자가 특징 연결(Feature Concatenation), 어텐션 기반 융합(Attention-Based Fusion), 조건부 라우팅(Conditional Routing), 다중 작업 특화 출력(Multiple Task-Specific Output)을 구현할 수 있도록 한다.

출력 계층(Output Layer)은 학습 목적(Learning Objective)과 관련 손실 함수(Loss Function)에 따라 설계해야 한다. 다중 클래스 분류 모델(Multiclass Classification Model)은 일반적으로 CrossEntropyLoss에 사용하기 위해 정규화되지 않은 로짓(Unnormalized Logit)을 반환하며, 이진 분류 모델(Binary Classification Model)은 BCEWithLogitsLoss에 사용하기 위한 로짓(Logit)을 반환할 수 있다. 회귀 모델(Regression Model)은 일반적으로 연속적인 수치 출력(Continuous Numerical Output)을 생성한다. 불필요한 출력 활성화(Output Activation)를 피하면 수치적 안정성(Numerical Stability)과 선택된 목적함수(Objective Function)와의 호환성을 유지하는 데 도움이 된다.

가중치 초기화(Weight Initialization)는 신경망의 초기 최적화 동작(Early Optimization Behavior)에 영향을 미친다. 파이토치 계층은 일반적으로 기본 초기화 절차(Default Initialization Procedure)를 제공하지만, 특수 아키텍처(Specialized Architecture)는 명시적으로 구성된 초기화 전략(Initialization Strategy)을 통해 성능상의 이점을 얻을 수 있다. torch.nn.init 내부의 함수는 자비에 초기화(Xavier Initialization), 카이밍 초기화(Kaiming Initialization), 상수 초기화(Constant Initialization) 및 기타 접근 방식을 지원한다. 초기화 방식은 활성화 함수의 특성(Activation Characteristic)과 아키텍처 깊이(Architectural Depth)를 반영해야 한다.

가능한 경우 모델 구성(Model Configuration)은 하드코딩된 아키텍처 가정(Hardcoded Architectural Assumption)과 분리해야 한다. 생성자 인자(Constructor Argument)를 통해 입력 차원(Input Dimension), 은닉 계층 크기(Hidden Layer Size), 출력 클래스(Output Class), 드롭아웃 확률(Dropout Probability), 아키텍처 깊이를 정의할 수 있다. 구성 기반 모델 구축(Configuration-Driven Model Construction)은 체계적인 실험(Systematic Experimentation)을 가능하게 하고, 하이퍼파라미터 비교(Hyperparameter Comparison)를 간소화하며, 기본 모델 구현에 대한 광범위한 수정 없이 재현성(Reproducibility)을 지원한다.

장치 관리는 nn.Module 추상화에 통합되어 있다. model.to(device)를 호출하면 등록된 매개변수와 버퍼가 선택된 연산 장치(Computational Device)로 이동한다. 이후 순방향 실행을 수행하기 전에 입력 텐서를 호환되는 장치에 배치해야 한다. 개발자는 일반적으로 학습 가능한 매개변수에 대한 일관된 참조(Consistent Reference)를 유지하기 위해 최적화기를 구성하기 전에 모델의 장치 배치(Model Device Placement)를 완료해야 한다.

수치 정밀도(Numerical Precision)는 모듈 변환 인터페이스(Module Conversion Interface)와 자동 혼합 정밀도 메커니즘(Automatic Mixed Precision Mechanism)을 통해서도 관리할 수 있다. 모델은 일반적으로 매개변수를 float32로 유지하지만, 가속 학습(Accelerated Training) 과정에서 지원되는 연산은 float16 또는 bfloat16을 사용하여 실행될 수 있다. 모델 정의는 텐서 데이터 유형(Tensor Data Type)에 대한 불필요한 가정을 피하고 학습 파이프라인(Training Pipeline)에서 사용되는 정밀도 관리 전략(Precision Management Strategy)과의 호환성을 유지해야 한다.

train()과 eval() 메서드는 신경망 모듈의 동작 모드(Operating Mode)를 제어한다. 드롭아웃(Dropout)은 학습(Training)과 평가(Evaluation) 과정에서 서로 다르게 동작하며, 배치 정규화(Batch Normalization)는 통계 정보(Statistical Information)를 활용하는 방식을 변경한다. 이러한 메서드는 등록된 하위 모듈의 동작 모드를 재귀적으로 갱신(Recursive Update)한다. 올바른 모드 관리(Mode Management)는 일관된 학습 동작(Consistent Training Behavior), 검증 정확도(Validation Accuracy), 신뢰할 수 있는 추론 결과(Reliable Inference Result)를 확보하는 데 필수적이다.

매개변수 동결(Parameter Freezing)은 선택된 모델 구성 요소가 최적화 과정에서 변경되지 않도록 한다. 지정된 매개변수에 requires_grad=False를 설정하면 오토그래드(Autograd)가 해당 매개변수의 기울기를 계산하지 않는다. 이러한 기법은 사전 학습된 특징 추출기(Pretrained Feature Extractor)를 유지하면서 새롭게 도입된 예측 헤드(Prediction Head)를 최적화하는 전이 학습(Transfer Learning)에서 특히 유용하다. 최적화기 구성(Optimizer Configuration)은 의도한 학습 가능 매개변수 부분집합(Trainable Parameter Subset)을 반영해야 한다.

사전 학습 모델 통합(Pretrained Model Integration)은 일반적으로 선택된 아키텍처 구성 요소를 교체하거나 확장하는 과정을 포함한다. 개발자는 기존 특징 추출 네트워크(Feature Extraction Network)를 불러오고 해당 분류 헤드(Classification Head)를 작업 특화 모듈(Task-Specific Module)로 교체할 수 있다. 이러한 접근 방식은 개발 노력(Development Effort)을 줄이고 레이블이 지정된 데이터(Labeled Data)가 제한된 경우 학습 효율성(Learning Efficiency)을 향상시킬 수 있다. 사전 학습 모델의 입력 규칙(Pretrained Input Convention)과 대상 데이터세트(Target Dataset) 간의 호환성을 검증해야 한다.

state_dict() 메서드는 등록된 모델 매개변수와 영속적 버퍼(Persistent Buffer)에 대한 표준화된 표현(Standardized Representation)을 제공한다. 이러한 표현은 저장할 수 있으며 이후 load_state_dict()를 사용하여 복원할 수 있다. 모델 아키텍처와 매개변수 상태(Parameter State)를 분리하면 체크포인트 관리(Checkpoint Management), 전이 학습, 실험 비교(Experimental Comparison), 배포(Deployment)를 지원할 수 있다. 신뢰할 수 있는 모델 재구성(Model Reconstruction)을 위해 아키텍처 구성(Architectural Configuration)도 함께 보존해야 한다.

모델 검증(Model Verification)은 합성 입력 텐서(Synthetic Input Tensor) 또는 실제 입력 텐서(Actual Input Tensor)를 사용한 대표적인 순방향 실행 테스트(Forward Execution Test)에서 시작해야 한다. 개발자는 출력 차원(Output Dimension), 수치 데이터 유형(Numerical Data Type), 장치 배치(Device Placement), 유한하지 않은 값(Non-Finite Value)의 존재 여부를 검사해야 한다. 최소 역방향 실행 테스트(Minimal Backward Execution Test)를 추가로 수행하면 학습 가능한 매개변수가 기울기를 전달받는지, 아키텍처가 의도한 최적화 절차(Optimization Procedure)와 호환되는지를 확인할 수 있다.

모델 검사(Model Inspection)는 아키텍처 복잡도(Architectural Complexity)와 연산 요구 사항(Computational Requirement)에 대한 유용한 정보를 제공한다. 매개변수 개수(Parameter Count)는 등록된 텐서(Registered Tensor)를 기반으로 계산할 수 있으며, named_modules()와 named_parameters()는 내부 모델 계층 구조(Internal Model Hierarchy)를 노출한다. 추가적인 프로파일링 유틸리티(Profiling Utility)는 연산 비용(Computational Cost), 활성화 메모리 소비량(Activation Memory Consumption), 실행 지연 시간(Execution Latency)을 추정할 수 있다. 이러한 측정은 합리적인 아키텍처 의사결정(Architectural Decision)과 하드웨어 자원 계획(Hardware Resource Planning)을 지원한다.

순방향 훅(Forward Hook)과 역방향 훅(Backward Hook)은 아키텍처를 광범위하게 수정하지 않고도 모델 실행의 특정 측면을 관찰할 수 있는 메커니즘을 제공한다. 순방향 훅은 중간 활성화 값(Intermediate Activation)을 수집할 수 있으며, 전체 역방향 훅(Full Backward Hook)은 기울기 관련 정보(Gradient-Related Information)를 검사할 수 있다. 이러한 메커니즘은 디버깅(Debugging), 특징 시각화(Feature Visualization), 수치적 진단(Numerical Diagnostics), 모델 해석 가능성(Model Interpretability)에 유용하지만, 불필요한 훅은 추가적인 실행 오버헤드(Execution Overhead)를 발생시킬 수 있다.

잘 설계된 nn.Module 구현은 모델 연산(Model Computation)과 외부 학습 책임(External Training Responsibility) 간의 명확한 경계(Clear Boundary)를 유지해야 한다. 데이터 로딩(Data Loading), 손실 집계(Loss Aggregation), 최적화기 갱신(Optimizer Update), 실험 로깅(Experiment Logging), 체크포인트 스케줄링(Checkpoint Scheduling)은 일반적으로 forward 메서드 외부에서 관리해야 한다. 이러한 분리는 아키텍처 재사용성(Architectural Reusability)을 향상시키고 동일한 모델이 서로 다른 학습, 평가, 추론(Inference), 배포 워크플로(Deployment Workflow)에 참여할 수 있도록 한다.

궁극적으로 nn.Module을 활용한 모델 정의는 파이토치 학습 파이프라인(PyTorch Training Pipeline)의 아키텍처 기반(Architectural Foundation)을 확립한다. 등록된 매개변수, 재사용 가능한 계층(Reusable Layer), 명시적인 순방향 연산(Explicit Forward Computation), 계층적 모듈 구성(Hierarchical Module Organization), 표준화된 상태 관리(Standardized State Management)를 결합함으로써 개발자는 유연성과 유지보수성을 갖춘 신경망(Flexible and Maintainable Neural Network)을 구축할 수 있다. 이러한 기능은 이후의 학습 루프(Training Loop), 검증 절차(Validation Procedure), 혼합 정밀도 실행(Mixed Precision Execution), 체크포인트 관리, 운영 환경 배포(Production Deployment)를 지원한다.

## 03.05 Training Loop from Scratch [w/Code]

![](images/image6.png){width="7.268055555555556in" height="7.268055555555556in"}

파이토치(PyTorch)에서 처음부터 직접 구현하는 학습 루프(Training Loop from Scratch)는 전체 신경망 최적화 과정(Neural Network Optimization Process)에 대한 명시적인 제어(Explicit Control)를 제공한다. 많은 운영 세부 사항을 자동화하는 고수준 학습 인터페이스(High-Level Training Interface)와 달리 사용자 정의 학습 루프(Custom Training Loop)는 각 학습 반복(Training Iteration)에서 데이터가 처리되고, 예측값이 생성되며, 손실이 계산되고, 기울기가 전파되며, 모델 매개변수가 갱신되는 방식을 개발자가 직접 정의할 수 있도록 한다.

파이토치 학습 루프의 기본 구성 요소(Fundamental Component)에는 신경망 모델(Neural Network Model), 학습 데이터 로더(Training DataLoader), 손실 함수(Loss Function), 최적화기(Optimizer)가 포함된다. 모델은 연산 아키텍처(Computational Architecture)를 정의하며, 데이터 로더는 입력 샘플(Input Sample)과 이에 대응하는 목표값(Target)을 미니배치(Mini-Batch) 단위로 제공한다. 손실 함수는 예측 오차(Prediction Error)를 측정하고, 최적화기는 자동 미분(Automatic Differentiation)을 통해 생성된 기울기(Gradient)를 사용하여 학습 가능한 매개변수(Trainable Parameter)를 조정한다.

학습을 시작하기 전에 모델과 관련 연산 자원(Computational Resource)을 일관되게 초기화해야 한다. 개발자는 난수 시드(Random Seed)를 설정하고, 하이퍼파라미터(Hyperparameter)를 구성하며, 적절한 연산 장치(Computational Device)를 선택하고, 모델 아키텍처(Model Architecture)를 인스턴스화(Instantiation)해야 한다. 이러한 초기화 절차(Initialization Procedure)는 이후의 최적화(Optimization), 성능 측정(Performance Measurement), 재현성 검증(Reproducibility Verification)이 수행되는 실험 조건(Experimental Condition)을 확립한다.

장치 관리(Device Management)는 사용자 정의 학습 루프의 필수적인 책임이다. 모델은 일반적으로 model.to(device)를 통해 선택된 CPU 또는 가속기(Accelerator)로 이동하며, 입력 텐서(Input Tensor)와 목표 텐서(Target Tensor)는 배치 처리(Batch Processing) 과정에서 해당 장치로 이동한다. 일관된 장치 배치(Consistent Device Placement)는 연산 비호환성(Computational Incompatibility)을 방지하고 동일한 학습 구현(Training Implementation)이 최소한의 수정으로 서로 다른 하드웨어 환경(Hardware Environment)에서 동작할 수 있도록 한다.

손실 함수는 의도한 학습 목적(Learning Objective)과 모델 출력 표현(Model Output Representation)에 부합해야 한다. CrossEntropyLoss는 일반적으로 다중 클래스 분류(Multiclass Classification)에 사용되며, BCEWithLogitsLoss는 이진 분류(Binary Classification)와 다중 레이블 분류(Multilabel Classification)를 지원한다. MSELoss 또는 L1Loss는 회귀 작업(Regression Task)에 적용할 수 있다. 적절한 손실 함수를 선택하면 최적화 과정이 학습 문제(Learning Problem)의 수학적 요구 사항(Mathematical Requirement)을 반영하도록 보장할 수 있다.

최적화기 초기화(Optimizer Initialization)는 학습 전반에서 사용되는 매개변수 갱신 메커니즘(Parameter Update Mechanism)을 확립한다. 파이토치는 torch.optim 모듈을 통해 확률적 기울기 하강법(Stochastic Gradient Descent), Adam, AdamW와 같은 최적화 알고리즘(Optimization Algorithm)을 제공한다. 최적화기는 모델의 학습 가능한 매개변수와 함께 학습률(Learning Rate), 모멘텀(Momentum), 가중치 감쇠(Weight Decay) 등의 구성 값을 전달받으며, 이러한 값은 수렴 동작(Convergence Behavior)과 일반화 성능(Generalization Performance)에 영향을 미친다.

외부 학습 루프(Outer Training Loop)는 일반적으로 사전에 정의된 에포크(Epoch) 횟수에 따라 반복적으로 실행된다. 에포크는 학습 데이터 로더에 대한 한 번의 완전한 반복 처리를 의미하지만, 샘플링 전략(Sampling Strategy)에 따라 실제 처리되는 샘플은 달라질 수 있다. 각 에포크의 시작 시점에서 개발자는 일반적으로 학습 모드(Training Mode)를 활성화하고, 지표 누적 변수(Metric Accumulator)를 초기화하며, 워크플로에 필요한 에포크 의존적 샘플링(Epoch-Dependent Sampling) 또는 학습률 구성(Learning Rate Configuration)을 준비한다.

내부 학습 루프(Inner Training Loop)는 데이터 로더가 제공하는 개별 미니배치를 처리한다. 각각의 반복 과정에서 입력 데이터(Input Data)와 이에 대응하는 목표값을 가져오고, 선택된 장치로 이동시킨 후 최적화에 필요한 연산 작업(Computational Operation)을 수행한다. 이러한 미니배치 접근 방식(Mini-Batch Approach)은 사용 가능한 모든 샘플을 가속기 메모리(Accelerator Memory)에 동시에 적재하지 않고도 신경망이 대규모 데이터세트(Large-Scale Dataset)로부터 학습할 수 있도록 한다.

model.train()을 호출하면 등록된 신경망 모듈(Registered Neural Network Module)의 학습 동작(Training Behavior)이 활성화된다. 드롭아웃(Dropout)과 배치 정규화(Batch Normalization)와 같은 구성 요소는 이러한 모드에 따라 연산 방식을 조정한다. 드롭아웃은 확률적 정규화(Stochastic Regularization)를 도입하며, 배치 정규화는 일반적으로 누적 통계량(Running Statistics)을 갱신한다. 동일한 실행 과정(Execution Process)에서 학습과 검증 절차(Validation Procedure)가 번갈아 수행되는 경우 학습 모드를 명시적으로 설정하는 것이 특히 중요하다.

기울기 초기화(Gradient Initialization)는 일반적으로 새로운 최적화 단계(Optimization Step)에 대한 기울기를 계산하기 전에 수행된다. optimizer.zero_grad() 메서드는 최적화 대상 매개변수와 관련된 이전 누적 기울기(Accumulated Gradient)를 초기화한다. 적절한 구성에서 set_to_none=True를 사용하면 불필요한 메모리 연산(Memory Operation)을 감소시킬 수 있다. 적절한 기울기 초기화(Gradient Clearing)가 이루어지지 않으면 반복적인 역방향 연산(Backward Operation)에 의해 의도하지 않은 기울기가 누적되어 잘못된 매개변수 갱신(Parameter Update)이 발생할 수 있다.

순방향 전파(Forward Propagation)는 model(inputs)와 같은 표준 호출 가능 인터페이스(Standard Callable Interface)를 사용하여 입력 텐서를 모델에 전달함으로써 수행된다. 생성된 예측값(Prediction)은 현재 매개변수 구성(Parameter Configuration)에서 신경망이 나타내는 동작을 표현한다. 이러한 연산 과정에서 파이토치 오토그래드(PyTorch Autograd)는 이후의 역방향 전파 단계(Backward Propagation Stage)에서 기울기를 계산하는 데 필요한 미분 가능한 연산 관계(Differentiable Computational Relationship)를 기록한다.

손실 계산(Loss Computation)은 선택된 목적함수(Objective Function)를 통해 모델 예측값(Model Prediction)과 이에 대응하는 목표값을 비교한다. 그 결과로 생성되는 스칼라 손실(Scalar Loss)은 현재 미니배치에 대한 최적화 목적(Optimization Objective)을 나타낸다. 복잡한 학습 시스템(Learning System)은 분류 손실(Classification Loss), 회귀 손실(Regression Loss), 보조 목적함수(Auxiliary Objective), 정규화 항(Regularization Term)을 여러 학습 요구 사항(Learning Requirement)을 동시에 반영하는 가중 총손실(Weighted Total Loss)로 결합할 수 있다.

역방향 전파(Backward Propagation)는 loss.backward()를 호출함으로써 시작된다. 파이토치는 기록된 연산 그래프(Computation Graph)를 역순으로 탐색하고 학습 가능한 매개변수에 대한 기울기를 계산한다. 이러한 기울기는 개별 매개변수의 변화가 목적함수에 어떠한 영향을 미치는지를 나타낸다. 자동 미분은 모델 내부의 모든 계층(Layer)과 연산 작업에 대한 기울기 방정식(Gradient Equation)을 개발자가 직접 유도해야 하는 필요성을 제거한다.

optimizer.step() 메서드는 역방향 전파 과정에서 생성된 기울기를 사용하여 모델 매개변수(Model Parameter)를 갱신한다. 구체적인 갱신 규칙(Update Rule)은 선택된 최적화 알고리즘과 해당 알고리즘의 내부 상태(Internal State)에 따라 결정된다. 이러한 연산은 일반적인 최적화 반복(Optimization Iteration)을 완료하며, 이후 갱신된 모델은 다음 미니배치를 처리한다. 반복적인 실행을 통해 신경망은 지정된 학습 목적함수(Training Objective)를 최소화하는 방향으로 점진적으로 조정된다.

학습 손실(Training Loss)은 에포크 전체의 최적화 진행 상황(Optimization Progress)을 측정하기 위해 체계적으로 누적해야 한다. 손실 함수가 각 미니배치에 대한 평균값(Mean Value)을 반환하는 경우, 일반적인 샘플별 평균화(Per-Sample Averaging) 조건에서 해당 값에 샘플 개수(Sample Count)를 곱하면 샘플 가중 집계(Sample-Weighted Aggregation)를 수행할 수 있다. 누적 손실(Accumulated Loss)을 처리된 전체 샘플 개수로 나누면 서로 다른 배치 크기(Batch Size)로 인해 발생하는 측정 왜곡(Measurement Distortion)을 방지할 수 있다.

학습 지표(Training Metric)는 목적함수 이외에도 모델 동작(Model Behavior)에 대한 추가적인 정보를 제공한다. 분류 정확도(Classification Accuracy), 회귀 오차(Regression Error), 기타 작업 특화 측정값(Task-Specific Measurement)은 불필요한 연산 그래프를 유지하지 않고 모델 예측값으로부터 계산할 수 있다. 지표 계산(Metric Calculation)과 로깅(Logging)에 연산 그래프로부터 분리된 텐서(Detached Tensor)를 사용하면 반복적인 학습 과정에서 의도하지 않은 메모리 증가(Memory Growth)를 방지하는 데 도움이 된다.

학습률 스케줄링(Learning Rate Scheduling)은 사전에 정의된 전략이나 관찰된 모델 성능(Model Performance)에 따라 최적화 단계의 크기(Optimization Step Size)를 변경한다. 파이토치는 단계 기반 감쇠(Step-Based Decay), 코사인 어닐링(Cosine Annealing), 지수 감쇠(Exponential Decay), 성능 의존적 조정(Performance-Dependent Adjustment)을 위한 스케줄러(Scheduler)를 제공한다. 개발자는 스케줄러 갱신(Scheduler Update)이 각 최적화기 갱신 단계 이후, 에포크 종료 시점, 또는 검증 지표 계산(Validation Metric Calculation) 이후에 수행되어야 하는지를 결정해야 한다.

기울기 누적(Gradient Accumulation)은 여러 미니배치가 하나의 매개변수 갱신에 기여할 수 있도록 한다. 개발자는 각각의 역방향 연산 이후 기울기를 초기화하고 매개변수를 갱신하는 대신 지정된 반복 횟수에 걸쳐 기울기를 누적한다. 의도한 유효 배치 크기(Effective Batch Size)와 기울기 크기(Gradient Magnitude)를 유지하기 위해서는 적절한 손실 스케일링(Loss Scaling)과 불완전한 누적 구간(Incomplete Accumulation Interval)에 대한 처리가 필요하다.

기울기 클리핑(Gradient Clipping)은 최적화 과정에서 지나치게 큰 기울기를 제한하기 위한 메커니즘을 제공한다. torch.nn.utils.clip_grad_norm\\_()과 같은 함수는 optimizer.step()이 실행되기 전에 전체 기울기 노름(Combined Gradient Norm)을 제한할 수 있다. 이러한 기법은 기울기 폭발(Exploding Gradient)에 취약한 아키텍처에서 특히 유용하지만, 클리핑 임계값(Clipping Threshold)은 관찰된 학습 동작과 수치적 요구 사항(Numerical Requirement)에 따라 선택해야 한다.

학습 루프에는 불안정한 최적화 동작(Unstable Optimization Behavior)을 식별하기 위한 기본적인 수치 진단(Numerical Diagnostics)이 포함되어야 한다. 유한하지 않은 손실(Non-Finite Loss), 유효하지 않은 기울기(Invalid Gradient), 예상하지 못한 텐서 차원(Unexpected Tensor Dimension), 과도한 메모리 소비량(Excessive Memory Consumption)은 모델 아키텍처, 데이터 준비(Data Preparation), 하이퍼파라미터 구성(Hyperparameter Configuration)의 문제를 나타낼 수 있다. 이러한 조건을 조기에 감지하면 실패하는 학습 실험(Training Experiment)에 연산 자원이 불필요하게 소비되는 것을 방지할 수 있다.

사용자 정의 학습 루프는 검증(Validation), 체크포인트 관리(Checkpoint Management), 실험 추적(Experiment Tracking), 혼합 정밀도 실행(Mixed Precision Execution)과의 명확한 인터페이스(Clear Interface)를 유지해야 한다. 이러한 책임은 모든 연산을 단일 루프(Single Loop)에 포함하는 대신 독립적인 함수(Independent Function) 또는 재사용 가능한 구성 요소(Reusable Component)로 구현할 수 있다. 이러한 모듈화된 구성(Modular Organization)은 디버깅(Debugging)을 간소화하고 최적화 과정의 근본적인 재구성 없이도 후속 기능 확장(Subsequent Extension)을 가능하게 한다.

궁극적으로 처음부터 학습 루프를 직접 구현하는 것은 파이토치 실행 및 최적화 수명주기(PyTorch Execution and Optimization Lifecycle)에 대한 실질적인 이해를 확립한다. 데이터 로딩(Data Loading), 순방향 전파, 손실 계산, 역방향 전파, 매개변수 갱신, 지표 집계(Metric Aggregation)를 명시적으로 조정함으로써 개발자는 연구 및 산업용 인공지능 응용 분야(Research and Industrial AI Application)를 위한 신뢰성(Reliability), 재현성(Reproducibility), 확장성(Scalability)을 갖춘 학습 워크플로(Training Workflow)를 구축하는 데 필요한 유연성(Flexibility)을 확보할 수 있다.

## 03.06 Validation and Test Loop [w/Code]

![](images/image7.png){width="7.268055555555556in" height="7.268055555555556in"}

파이토치(PyTorch)의 검증 및 테스트 루프(Validation and Test Loop)는 매개변수 최적화(Parameter Optimization)와 독립적으로 신경망 성능(Neural Network Performance)을 평가하기 위한 구조화된 메커니즘을 제공한다. 학습 루프(Training Loop)가 기울기(Gradient)를 사용하여 모델 매개변수(Model Parameter)를 갱신하는 반면, 평가 루프(Evaluation Loop)는 학습된 모델이 이전에 접하지 않은 데이터(Unseen Data)를 얼마나 효과적으로 처리하는지 측정한다. 이러한 절차는 일반화(Generalization) 모니터링, 과적합(Overfitting) 식별, 모델 선택(Model Selection), 신뢰할 수 있는 성능 추정(Performance Estimation)에 필수적이다.

검증(Validation)과 테스트(Test)는 머신러닝 수명주기(Machine Learning Lifecycle)에서 서로 다른 목적을 수행한다. 검증은 학습 진행 상황(Learning Progress)을 모니터링하고, 구성을 비교하며, 모델 선택을 지원하기 위해 모델 개발(Model Development) 과정에서 수행된다. 테스트는 일반적으로 모델 아키텍처(Model Architecture), 하이퍼파라미터(Hyperparameter), 선택 기준(Selection Criterion)이 최종적으로 확정된 이후에 수행된다. 이러한 구분을 유지하면 평가 편향(Evaluation Bias)을 방지하고 최종 성능 측정(Final Performance Measurement)의 독립성(Independence)을 보존할 수 있다.

신뢰할 수 있는 평가 워크플로(Evaluation Workflow)는 적절한 데이터세트 분할(Dataset Partitioning)에서 시작된다. 학습 데이터세트(Training Dataset), 검증 데이터세트(Validation Dataset), 테스트 데이터세트(Test Dataset)는 서로 중복되지 않는 샘플을 포함하고 의도한 응용 환경(Application Environment)을 대표해야 한다. 문제의 특성에 따라 데이터세트 간 정보 누출(Information Leakage)을 방지하기 위해 계층화 샘플링(Stratified Sampling), 시간순 분리(Chronological Separation), 대상별 그룹화(Subject-Based Grouping), 생산 배치(Production Batch) 또는 데이터 수집 세션(Acquisition Session)별 그룹화가 필요할 수 있다.

검증 및 테스트 데이터 로더(Validation and Test DataLoader)는 일반적으로 결정론적 전처리(Deterministic Preprocessing)와 안정적인 샘플링 구성(Stable Sampling Configuration)을 사용해야 한다. 평가는 일관된 조건에서 모델 동작(Model Behavior)을 측정해야 하므로 무작위 증강(Random Augmentation)은 일반적으로 비활성화한다. 셔플링(Shuffling)은 대체로 필요하지 않으며, 성능 측정에 사용 가능한 모든 평가 샘플(Evaluation Sample)이 반영되도록 불완전한 마지막 배치(Incomplete Final Batch)도 유지해야 한다.

model.eval() 메서드(Method)는 파이토치 신경망의 평가 모드(Evaluation Mode)를 설정한다. 이 메서드는 드롭아웃(Dropout)과 배치 정규화(Batch Normalization)를 포함한 등록된 모듈(Registered Module)의 동작 방식을 재귀적으로 변경한다. 드롭아웃은 비활성화되며, 표준 배치 정규화 계층(Standard Batch Normalization Layer)은 누적 통계량(Running Statistics)을 추적하도록 구성된 경우 해당 통계량을 사용한다. 따라서 올바른 평가 모드 설정은 대표성 있는 예측값(Representative Prediction)을 확보하는 데 필수적이다.

평가 모드는 기울기 계산(Gradient Calculation)을 자동으로 비활성화하지 않는다. 개발자는 일반적인 검증 및 테스트 루프를 실행할 때 torch.no_grad() 또는 torch.inference_mode()를 명시적으로 사용해야 한다. 이러한 메커니즘은 불필요한 기울기 추적(Gradient Tracking)을 방지하고 메모리 소비량(Memory Consumption)을 감소시킨다. inference_mode() 컨텍스트(Context)는 특정 오토그래드 관련 오버헤드(Autograd-Related Overhead)를 추가로 제거하지만, 이후 기울기 추적이 적용되는 연산(Gradient-Tracked Operation)에 대한 제약 사항을 부과한다.

일반적인 검증 루프(Validation Loop)는 검증 데이터 로더가 제공하는 미니배치(Mini-Batch)를 반복적으로 처리한다. 각각의 반복 과정에서 입력 텐서(Input Tensor)와 목표값(Target Value)을 가져오고, 선택된 연산 장치(Computational Device)로 이동시킨 후 순방향 실행(Forward Execution)을 수행한다. 학습 반복(Training Iteration)과 달리 검증 반복(Validation Iteration)은 일반적으로 역방향 전파(Backward Propagation) 또는 최적화기 갱신(Optimizer Update)을 호출하지 않으므로 학습 가능한 매개변수(Trainable Parameter)가 변경되지 않도록 보장한다.

검증 과정의 손실 계산(Loss Computation)은 일반적으로 학습 목적함수(Training Objective)와 일관된 목적함수(Objective Function)를 사용해야 한다. 이를 통해 개발자는 명확하게 정의된 조건에서 학습 손실(Training Loss)과 검증 손실(Validation Loss)을 비교할 수 있다. 그러나 학습 특화 정규화 항(Training-Specific Regularization Term), 확률적 증강(Stochastic Augmentation), 모듈 동작(Module Behavior)의 차이는 이러한 값의 비교 가능성(Comparability)에 영향을 미칠 수 있으므로 결과를 해석할 때 고려해야 한다.

정확한 손실 집계(Accurate Loss Aggregation)를 위해서는 미니배치 크기(Mini-Batch Size)와 손실 함수(Loss Function)의 축약 동작(Reduction Behavior)을 고려해야 한다. 각 배치 손실(Batch Loss)이 샘플에 대한 평균값(Mean Value)을 나타내는 경우, 누적하기 전에 해당 값에 샘플 개수(Sample Count)를 곱하면 샘플 가중 총합(Sample-Weighted Total)을 얻을 수 있다. 최종 평균값(Final Average)은 불완전한 마지막 배치를 포함하여 평가된 전체 샘플 개수로 이러한 총합을 나누어 계산한다.

평가 지표(Evaluation Metric)는 손실 값(Loss Value)에만 의존하기보다는 학습 작업(Learning Task)의 특성을 반영해야 한다. 분류 모델(Classification Model)은 정확도(Accuracy), 정밀도(Precision), 재현율(Recall), F1 점수(F1 Score)를 사용하여 평가할 수 있으며, 회귀 모델(Regression Model)은 평균 절대 오차(Mean Absolute Error), 평균 제곱근 오차(Root Mean Squared Error), 기타 도메인 특화 측정값(Domain-Specific Measurement)을 요구할 수 있다. 지표 선택(Metric Selection)은 모델 개발 전반에서 일관성을 유지해야 한다.

예측 처리(Prediction Processing)는 원시 모델 출력(Raw Model Output)을 평가에 적합한 표현(Representation)으로 변환한다. 다중 클래스 분류(Multiclass Classification)는 일반적으로 예측 클래스(Predicted Class)를 식별하기 위해 argmax 연산을 사용하며, 이진 분류(Binary Classification)는 시그모이드 변환(Sigmoid Transformation)을 적용한 후 결정 임계값(Decision Threshold)을 사용할 수 있다. 회귀 출력(Regression Output)은 원래 목표값(Original Target Value)과 비교하기 전에 역정규화(Inverse Normalization) 또는 단위 변환(Unit Conversion)이 필요할 수 있다.

일부 평가 지표는 독립적으로 계산된 미니배치 결과(Mini-Batch Result)의 평균을 구하는 방식으로는 정확하게 계산할 수 없다. 매크로 평균 F1(Macro-Averaged F1), 수신자 조작 특성 곡선 아래 면적(Area Under the Receiver Operating Characteristic Curve), 평균 정밀도의 평균(Mean Average Precision)과 같은 지표는 누적된 예측값(Accumulated Prediction), 목표값 또는 충분한 전역 통계량(Global Statistics)을 요구하는 경우가 많다. 따라서 평가 루프는 각 지표의 수학적 정의(Mathematical Definition)에 적합한 집계 절차(Aggregation Procedure)를 구현해야 한다.

예측값 및 목표값 누적(Prediction and Target Accumulation)은 불필요한 가속기 메모리 소비량(Accelerator Memory Consumption)을 방지하기 위해 신중하게 관리해야 한다. 개발자는 출력 텐서(Output Tensor)를 연산 그래프로부터 분리(Detach)하고 후속 분석(Subsequent Analysis)을 위해 저장하기 전에 CPU 메모리로 이동할 수 있다. 대규모 평가 데이터세트(Large-Scale Evaluation Dataset)의 경우 점진적 지표 계산(Incremental Metric Computation) 또는 구조화된 예측 결과 저장(Structured Prediction Storage)이 모든 출력 텐서를 메모리에 유지하는 방식보다 확장성이 높은 대안을 제공할 수 있다.

검증 빈도(Validation Frequency)는 학습 과정에서 모델 성능(Model Performance)을 얼마나 자주 측정할 것인지를 결정한다. 많은 워크플로는 각 에포크(Epoch)의 종료 시점에 검증을 수행하며, 대규모 학습 시스템(Large-Scale Training System)은 사전에 정의된 최적화 단계(Optimization Step) 횟수 이후에 평가를 수행할 수 있다. 선택된 검증 빈도는 연산 오버헤드(Computational Overhead), 적시에 제공되는 성능 피드백(Performance Feedback)의 필요성, 예상되는 모델 개선 속도(Model Improvement Rate) 간의 균형을 고려해야 한다.

학습 성능(Training Performance)과 검증 성능(Validation Performance)을 비교하면 일반화 동작(Generalization Behavior)에 대한 유용한 정보를 얻을 수 있다. 학습 손실이 감소하는 동시에 검증 손실이 증가하는 현상은 과적합을 나타낼 수 있으며, 지속적으로 높은 손실은 과소적합(Underfitting) 또는 최적화 문제(Optimization Difficulty)를 의미할 수 있다. 이러한 패턴은 데이터세트 특성(Dataset Characteristic), 평가 지표, 전체 학습 목적(Learning Objective)과 함께 종합적으로 해석해야 한다.

검증 결과(Validation Result)는 모델 선택과 조기 종료 메커니즘(Early Stopping Mechanism)을 지원하는 데 자주 사용된다. 개발자는 가장 낮은 검증 손실 또는 가장 높은 작업 특화 평가 지표(Task-Specific Evaluation Metric)에 해당하는 모델 상태(Model State)를 보존할 수 있다. 조기 종료(Early Stopping)는 모니터링 대상 성능(Monitored Performance)이 사전에 정의된 구간 동안 개선되지 않을 경우 학습을 종료할 수 있으며, 이를 통해 불필요한 연산을 감소시키고 장기간 지속되는 과적합을 제한할 수 있다.

학습률 스케줄러(Learning Rate Scheduler) 역시 검증 결과에 의존할 수 있다. 예를 들어, ReduceLROnPlateau는 구성된 기준에 따라 모니터링 대상 지표(Monitored Metric)의 개선이 중단되었을 때 학습률(Learning Rate)을 조정한다. 이러한 스케줄러는 평가가 완료된 이후 적절하게 집계된 검증 지표(Aggregated Validation Metric)를 전달받아야 하며, 이를 통해 학습률 조정(Learning Rate Adjustment)이 일관된 성능 측정 결과를 반영하도록 보장할 수 있다.

테스트 루프(Test Loop)는 일반적으로 검증 루프와 동일한 연산 구조(Computational Structure)를 따르지만 서로 다른 실험 목적(Experimental Purpose)을 수행한다. 테스트 루프는 추가적인 매개변수 최적화 또는 하이퍼파라미터 선택(Hyperparameter Selection) 없이 독립적인 테스트 데이터세트(Independent Test Dataset)를 사용하여 최종 확정된 모델(Finalized Model)을 평가한다. 보고된 결과가 의도한 모델 상태에 대응하도록 테스트를 수행하기 전에 선택된 체크포인트(Selected Checkpoint)를 복원해야 한다.

테스트 결과(Test Result)는 재현성(Reproducibility)과 의미 있는 해석(Meaningful Interpretation)을 지원하기 위한 충분한 정보를 포함해야 한다. 관련 기록에는 데이터세트 버전(Dataset Version), 모델 체크포인트 식별자(Model Checkpoint Identifier), 전처리 구성(Preprocessing Configuration), 결정 임계값, 지표 정의(Metric Definition), 연산 환경(Computational Environment)이 포함된다. 상세한 예측 결과(Detailed Prediction)와 오류 분석(Error Analysis)은 집계 지표(Aggregate Metric)에서 드러나지 않을 수 있는 성능 한계(Performance Limitation)를 추가로 식별할 수 있다.

분산 평가(Distributed Evaluation)는 참여하는 연산 프로세스(Computational Process) 전반에 걸쳐 조정된 지표 집계(Coordinated Metric Aggregation)를 요구한다. 각 프로세스는 데이터세트의 서로 다른 부분집합(Subset)을 평가할 수 있으므로 샘플 개수, 손실 총합(Loss Total), 기타 지표 통계량(Metric Statistics)에 대한 전역 축약 연산(Global Reduction)이 필요하다. 개발자는 편향된 최종 성능 측정(Biased Final Performance Measurement)을 방지하기 위해 분산 샘플러 패딩(Distributed Sampler Padding)에 의해 발생하는 중복 샘플(Duplicated Sample)을 고려해야 한다.

평가 루프는 명확하게 정의된 입력과 출력(Input and Output)을 갖는 재사용 가능한 함수(Reusable Function)로 구현해야 한다. 함수는 모델, 데이터 로더, 손실 함수, 연산 장치, 지표 구성(Metric Configuration)을 입력으로 전달받고 집계된 성능 측정값(Aggregated Performance Measurement)을 반환할 수 있다. 평가 논리(Evaluation Logic)와 학습 논리(Training Logic)를 분리하면 유지보수성(Maintainability)이 향상되고 일관된 검증, 테스트, 벤치마킹(Benchmarking), 체크포인트 비교(Checkpoint Comparison)를 지원할 수 있다.

궁극적으로 검증 및 테스트 루프는 파이토치 학습 파이프라인(PyTorch Training Pipeline)의 성능 검증 기반(Performance Verification Foundation)을 확립한다. 적절한 모델 모드(Model Mode), 비활성화된 기울기 추적(Disabled Gradient Tracking), 독립적인 데이터세트(Independent Dataset), 정확한 지표 집계(Accurate Metric Aggregation), 재현 가능한 평가 절차(Reproducible Evaluation Procedure)를 결합함으로써 개발자는 모델 일반화 성능(Model Generalization Performance)을 신뢰성 있게 평가하고, 연구(Research), 산업 개발(Industrial Development), 운영 환경 배포(Production Deployment) 전반에서 합리적인 의사결정(Informed Decision-Making)을 지원할 수 있다.

## 03.07 Checkpoint Best Last Model [w/Code]

![](images/image8.png){width="7.268055555555556in" height="7.268055555555556in"}

파이토치(PyTorch)의 체크포인트 관리(Checkpoint Management)는 머신러닝 수명주기(Machine Learning Lifecycle) 전반에서 모델 매개변수(Model Parameter), 최적화 상태(Optimization State), 학습 진행 상황(Training Progress)을 보존하기 위한 체계적인 메커니즘을 제공한다. 사전에 정의된 간격으로 관련 연산 상태(Computational State)를 저장함으로써 개발자는 중단된 실험(Interrupted Experiment)을 복구하고, 대안적인 모델 구성(Model Configuration)을 비교하며, 선택된 결과를 재현하고, 학습된 신경망(Trained Neural Network)을 후속 평가(Evaluation) 및 배포(Deployment)에 활용할 수 있다.

체크포인트(Checkpoint)는 학습 과정(Training Process)과 관련된 연산 상태를 저장한 스냅샷(Snapshot)을 나타낸다. 의도한 목적에 따라 체크포인트에는 모델 매개변수, 영속적 버퍼(Persistent Buffer), 최적화기 상태(Optimizer State), 학습률 스케줄러 상태(Learning Rate Scheduler State), 에포크 카운터(Epoch Counter), 평가 지표(Evaluation Metric)가 포함될 수 있다. 포괄적인 체크포인트 관리(Comprehensive Checkpoint Management)는 이전에 완료된 최적화 단계(Optimization Step)를 불필요하게 반복하지 않고 학습을 계속할 수 있도록 한다.

파이토치는 nn.Module 인스턴스(Instance)의 등록된 매개변수(Registered Parameter)와 영속적 버퍼에 접근하기 위한 표준화된 메커니즘으로 state_dict() 인터페이스(Interface)를 제공한다. 개발자는 전체 모델 객체(Model Object)를 직렬화(Serialization)하는 대신 일반적으로 모델의 상태 사전(State Dictionary)을 저장한다. 이러한 접근 방식은 아키텍처 구현(Architectural Implementation)과 학습된 수치 값(Learned Numerical Value)을 분리하고, 기존 파이썬 클래스 직렬화 구조(Python Class Serialization Structure)에 대한 의존성(Dependency)을 감소시킨다.

torch.save() 함수(Function)는 모델 상태 사전과 기타 지원되는 파이썬 객체(Python Object)를 체크포인트 파일(Checkpoint File)로 직렬화한다. 이에 대응하는 torch.load() 함수는 후속 처리를 위해 직렬화된 정보(Serialized Information)를 복원한다. 개발자는 학습 스크립트(Training Script), 평가 유틸리티(Evaluation Utility), 배포 준비 워크플로(Deployment Preparation Workflow)가 저장된 모델 상태(Stored Model State)를 신뢰성 있게 식별하고 해석할 수 있도록 일관된 체크포인트 형식(Checkpoint Format)과 디렉터리 구조(Directory Structure)를 확립해야 한다.

최적 모델(Best Model)과 마지막 모델(Last Model)의 구분은 효과적인 체크포인트 관리의 기본 요소이다. 최적 모델은 사전에 정의된 검증 지표(Validation Metric)에서 가장 우수한 값을 달성한 체크포인트를 나타내는 반면, 마지막 모델은 가장 최근에 저장된 학습 상태(Training State)를 나타낸다. 이러한 체크포인트는 서로 다른 운영 목적(Operational Purpose)을 수행하므로 일반적으로 별도의 산출물(Separate Artifact)로 유지해야 한다.

최적 모델 선택(Best Model Selection)은 명시적으로 정의된 모니터링 기준(Monitoring Criterion)을 요구한다. 분류 응용 분야(Classification Application)는 검증 정확도(Validation Accuracy) 또는 F1 점수(F1 Score)를 우선시할 수 있으며, 회귀 응용 분야(Regression Application)는 평균 절대 오차(Mean Absolute Error)를 우선시할 수 있다. 객체 검출 응용 분야(Object Detection Application)는 평균 정밀도의 평균(Mean Average Precision)을 우선시할 수 있다. 선택된 기준은 학습 손실(Training Loss)에만 의존하기보다는 의도한 학습 목적(Learning Objective)과 운영 요구 사항(Operational Requirement)을 반영해야 한다.

체크포인트 선택(Checkpoint Selection)을 시작하기 전에 지표 개선 방향(Direction of Metric Improvement)을 정의해야 한다. 정확도(Accuracy), F1 점수, 평균 정밀도의 평균과 같은 지표는 일반적으로 최대화(Maximization)하는 반면, 검증 손실(Validation Loss)과 회귀 오차(Regression Error)는 최소화(Minimization)한다. 체크포인트 관리 구현(Checkpoint Management Implementation)은 지금까지 관찰된 최적 지표 값(Best Observed Metric Value)을 유지하고, 구성된 개선 조건(Improvement Condition)이 충족되는 경우에만 최적 모델을 갱신해야 한다.

마지막 모델 체크포인트(Last Model Checkpoint)는 주로 학습 복구(Training Recovery)와 학습 재개(Training Continuation)를 지원하기 위한 것이다. 마지막 모델 체크포인트는 모델 상태(Model State), 최적화기 상태, 관련 진행 상황 카운터(Progress Counter)를 포함하여 가장 최근에 완료된 학습 단계(Training Stage)를 재구성하는 데 충분한 정보를 보존해야 한다. 최적 모델 체크포인트(Best Model Checkpoint)와 달리 마지막 모델의 교체는 일반적으로 검증 성능(Validation Performance)의 개선 여부가 아니라 체크포인트 저장 일정(Checkpoint Schedule)에 따라 결정된다.

이전 체크포인트로부터 학습을 재개해야 하는 경우 최적화기 상태 저장(Optimizer State Saving)은 필수적이다. Adam과 AdamW와 같은 최적화 알고리즘(Optimization Algorithm)은 기울기(Gradient)와 기울기 제곱(Squared Gradient)의 이동 평균(Moving Average)을 포함한 내부 정보(Internal Information)를 유지한다. 이러한 내부 상태(Internal State)를 복원하지 않고 모델 가중치(Model Weight)만 복원하면 이후의 최적화 동작(Optimization Behavior)이 변경되며, 재개된 실험이 기존 학습 궤적(Training Trajectory)을 따르지 못할 수 있다.

학습 워크플로(Training Workflow)에 동적 학습률 조정(Dynamic Learning Rate Adjustment)이 포함되어 있다면 학습률 스케줄러 상태도 보존해야 한다. 스케줄러(Scheduler)는 최적화 단계, 완료된 에포크(Completed Epoch), 모니터링 대상 성능(Monitored Performance)과 관련된 정보를 유지한다. 이러한 상태를 복원하면 재개된 학습이 기존 학습률 스케줄링 전략(Learning Rate Scheduling Strategy)을 의도하지 않게 처음부터 다시 시작하는 대신 적절한 학습률(Learning Rate)로 계속 진행되도록 보장할 수 있다.

포괄적인 학습 체크포인트(Comprehensive Training Checkpoint)는 일반적으로 모델 상태, 최적화기 상태, 스케줄러 상태(Scheduler State), 완료된 에포크, 전역 최적화 단계(Global Optimization Step), 최적 검증 지표(Best Validation Metric)에 대해 명확하게 이름이 지정된 항목을 포함하는 사전(Dictionary)을 사용한다. 추가 항목(Additional Entry)은 실험 식별자(Experiment Identifier)와 구성 정보(Configuration Information)를 보존할 수 있다. 표준화된 필드 이름(Standardized Field Name)은 체크포인트 해석(Checkpoint Interpretation)을 간소화하고 학습 및 평가 구성 요소 간의 호환성(Compatibility)을 향상시킨다.

체크포인트 복원(Checkpoint Restoration)은 적절한 구성을 사용하여 모델 아키텍처(Model Architecture)를 재구성하는 과정에서 시작된다. 이후 저장된 매개변수 상태(Parameter State)는 model.load_state_dict()를 통해 복원된다. 학습 재개가 필요한 경우 최적화기(Optimizer)와 스케줄러도 재구성하고 각각의 저장된 상태를 복원해야 한다. 이후 학습 루프(Training Loop)는 올바른 에포크 또는 최적화 단계부터 다시 실행되어야 한다.

torch.load()의 map_location 인자(Argument)는 직렬화된 텐서 저장 공간(Serialized Tensor Storage)의 장치 매핑(Device Mapping)을 제어할 수 있도록 한다. 이러한 기능은 GPU에서 생성된 체크포인트를 CPU 환경(CPU Environment)이나 서로 다른 가속기 구성(Accelerator Configuration)으로 불러오는 경우에 특히 유용하다. 명시적인 장치 관리(Explicit Device Management)는 체크포인트 이식성(Checkpoint Portability)을 향상시키고, 사용할 수 없는 장치(Unavailable Device) 또는 호환되지 않는 하드웨어 할당(Incompatible Hardware Assignment)으로 인해 발생하는 오류를 감소시킨다.

체크포인트 저장 빈도(Checkpoint Saving Frequency)는 복구 요구 사항(Recovery Requirement), 저장 공간 소비량(Storage Consumption), 입출력 오버헤드(Input/Output Overhead) 간의 균형을 고려해야 한다. 일반적인 학습 워크플로에서는 각 에포크 이후에 체크포인트를 저장하는 방식이 널리 사용되며, 장시간 실행되는 실험(Long-Running Experiment)은 추가적인 단계 기반 체크포인트(Step-Based Checkpoint)를 요구할 수 있다. 적절한 저장 빈도는 학습 시간(Training Duration), 모델 크기(Model Size), 인프라 신뢰성(Infrastructure Reliability), 잠재적으로 손실될 수 있는 연산 진행 상황(Computational Progress)의 허용 범위에 따라 결정된다.

체크포인트 보존 정책(Checkpoint Retention Policy)은 저장 공간 요구량(Storage Requirement)이 통제되지 않은 상태로 증가하는 것을 방지한다. 실용적인 전략은 최적 체크포인트(Best Checkpoint), 최신 체크포인트(Latest Checkpoint), 제한된 수의 주기적 과거 체크포인트(Periodic Historical Checkpoint)를 유지하는 것이다. 과거 상태(Historical State)는 학습 궤적 분석(Learning Trajectory Analysis)과 예상하지 못한 문제로부터의 복구를 지원하며, 오래되어 불필요한 파일(Obsolete File)을 자동으로 제거하면 장기간 실험(Extended Experiment)에서 저장 공간 활용률(Storage Utilization)을 관리 가능한 수준으로 유지할 수 있다.

체크포인트 무결성(Checkpoint Integrity)은 공유 서버(Shared Server), 분산 인프라(Distributed Infrastructure), 신뢰성이 낮은 저장 시스템(Unreliable Storage System)에서 학습을 수행할 때 특히 중요하다. 대상 파일(Destination File)을 교체하기 전에 체크포인트 데이터를 임시 파일(Temporary File)에 기록하면 불완전한 체크포인트 교체(Incomplete Checkpoint Replacement)의 위험을 감소시킬 수 있다. 파일 검증(File Validation), 체크섬(Checksum), 복원 테스트(Restoration Test)는 손상되거나 불완전한 산출물(Corrupted or Incomplete Artifact)을 식별하기 위한 추가적인 메커니즘을 제공한다.

재현 가능한 학습 재개(Reproducible Training Continuation)는 모델 및 최적화기 정보뿐만 아니라 난수 생성기 상태(Random Number Generator State)의 보존도 요구할 수 있다. 파이썬(Python), 넘파이(NumPy), 파이토치 CPU, 가속기의 난수 상태(Random State)는 샘플링(Sampling), 데이터 증강(Augmentation), 드롭아웃(Dropout), 기타 확률적 연산(Stochastic Operation)에 영향을 미칠 수 있다. 정확한 학습 재개(Exact Continuation)는 샘플러 진행 상태(Sampler Progress), 작업자 상태(Worker State), 결정론적 설정(Deterministic Setting), 일관된 연산 환경(Computational Environment)에도 의존할 수 있다.

혼합 정밀도 학습(Mixed Precision Training)은 기울기 스케일링(Gradient Scaling)이 사용되는 경우 추가적인 체크포인트 요구 사항(Checkpoint Requirement)을 발생시킨다. 기울기 스케일러(Gradient Scaler)는 동적 손실 스케일링(Dynamic Loss Scaling)을 제어하고 최적화 과정에서 발생하는 수치적 오버플로(Numerical Overflow)에 대응하기 위한 정보를 유지한다. 모델 및 최적화기와 함께 기울기 스케일러 상태(Gradient Scaler State)를 저장하고 복원하면 중단 이후 혼합 정밀도 학습을 재개할 때 일관된 수치적 동작(Numerical Behavior)을 유지하는 데 도움이 된다.

체크포인트 선택은 최종 테스트 데이터세트(Final Test Dataset)와 독립적으로 유지되어야 한다. 최적 모델은 검증 결과(Validation Result)를 사용하여 식별해야 하며, 테스트 데이터세트(Test Dataset)는 최종 확정된 모델(Finalized Model)을 평가하기 위한 목적으로만 사용해야 한다. 테스트 성능(Test Performance)에 따라 체크포인트를 반복적으로 선택하면 평가 편향(Evaluation Bias)이 발생하고, 보고된 일반화 성능 측정(Generalization Performance Measurement)의 신뢰성이 저하된다.

최적 모델이 반드시 마지막 학습 에포크(Final Training Epoch)에 해당하는 것은 아니다. 최적화가 진행됨에 따라 학습 성능(Training Performance)은 지속적으로 향상되는 반면, 과적합(Overfitting)으로 인해 검증 성능은 저하될 수 있다. 별도의 최적 모델 체크포인트를 유지하면 이후의 최적화 과정에서 일반화 성능(Generalization Performance)이 저하되더라도 이전에 달성한 우수한 검증 결과(Favorable Validation Result)를 계속 사용할 수 있도록 보장한다.

조기 종료 메커니즘(Early Stopping Mechanism)은 최적 모델 체크포인트 관리와 밀접하게 연관되어 있다. 조기 종료 제어기(Early Stopping Controller)는 검증 성능을 모니터링하고 사전에 정의된 개선 대기 구간(Patience Interval) 동안 성능 향상이 발생하지 않으면 학습을 종료한다. 학습이 종료된 이후 최적 체크포인트를 복원하여 최종 평가(Final Evaluation)를 수행할 수 있으며, 마지막 체크포인트는 복구 또는 추가 실험(Further Experiment)을 위해 계속 유지할 수 있다.

체크포인트 메타데이터(Checkpoint Metadata)는 저장된 모델 상태를 해석하는 데 필요한 핵심적인 맥락(Context)을 제공한다. 관련 정보에는 아키텍처 구성(Architecture Configuration), 데이터세트 버전(Dataset Version), 전처리 매개변수(Preprocessing Parameter), 소프트웨어 의존성(Software Dependency), 지표 정의(Metric Definition), 실험 식별자가 포함된다. 이러한 정보를 체크포인트와 함께 보존하면 추적 가능성(Traceability)이 향상되고, 장기간이 지난 이후 모델을 평가하거나 재사용할 때 발생할 수 있는 모호성(Ambiguity)을 감소시킬 수 있다.

분산 학습(Distributed Training)은 여러 프로세스가 서로 충돌하는 파일을 기록하는 것을 방지하기 위해 조정된 체크포인트 관리(Coordinated Checkpoint Management)를 요구한다. 일반적인 복제 기반 데이터 병렬 학습(Replicated Data Parallel Training)에서는 지정된 프로세스(Designated Process)가 체크포인트 직렬화(Checkpoint Serialization)를 수행한다. 샤딩 기반 학습 아키텍처(Sharded Training Architecture)는 참여하는 연산 자원(Computational Resource) 전반에서 분산 모델 상태(Distributed Model State)와 최적화기 상태를 올바르게 보존하기 위해 특수 체크포인트 인터페이스(Specialized Checkpoint Interface)를 요구할 수 있다.

체크포인트 로딩(Checkpoint Loading)은 보안(Security)과 아키텍처 호환성(Architectural Compatibility)도 고려해야 한다. 개발자는 신뢰할 수 없는 직렬화 객체(Untrusted Serialized Object)를 불러오는 것을 피하고, 체크포인트 형식이 지원하는 경우 가중치 전용 로딩(Weights-Only Loading)을 우선적으로 사용해야 한다. load_state_dict()의 엄격한 매개변수 일치 동작(Strict Parameter Matching Behavior)은 누락되거나 예상하지 못한 항목(Missing or Unexpected Entry)을 식별하는 데 도움이 되며, 의도적인 부분 로딩(Intentional Partial Loading)은 매개변수 이름(Parameter Name)과 차원(Dimension)에 대한 명시적인 검증(Explicit Verification)을 요구한다.

궁극적으로 효과적인 체크포인트 관리는 파이토치 학습 파이프라인(PyTorch Training Pipeline) 내부의 연속성(Continuity), 신뢰성(Reliability), 추적 가능성(Traceability)을 확립한다. 최적 모델과 마지막 모델의 체크포인트를 별도로 유지하면 개발자는 성능 기반 모델 선택(Performance-Based Model Selection)과 운영 목적의 학습 복구(Operational Training Recovery)를 구분할 수 있다. 표준화된 직렬화(Standardized Serialization), 상태 복원(State Restoration), 보존 정책(Retention Policy), 실험 메타데이터(Experiment Metadata)와 결합된 이러한 실무 방식은 재현 가능한 평가(Reproducible Evaluation)와 신뢰할 수 있는 인공지능 배포 워크플로(Dependable AI Deployment Workflow)를 지원한다.

## 03.08 Mixed Precision Training [w/Code]

![](images/image9.png){width="7.268055555555556in" height="7.268055555555556in"}

파이토치(PyTorch)의 혼합 정밀도 학습(Mixed Precision Training)은 신경망 학습 과정(Neural Network Training Process)에서 서로 다른 수치 정밀도 형식(Numerical Precision Format)을 결합하는 연산 최적화 기법(Computational Optimization Technique)이다. 모든 연산을 기존의 32비트 부동소수점 연산(32-bit Floating-Point Arithmetic)으로 수행하는 대신 선택된 연산을 낮은 정밀도 형식(Lower-Precision Format)으로 실행한다. 이러한 접근 방식은 허용 가능한 수치 정확도(Numerical Accuracy)를 유지하면서 연산 처리량(Computational Throughput)을 향상시키고, 메모리 소비량(Memory Consumption)을 감소시키며, 모델 학습(Model Training)을 가속화할 수 있다.

전통적인 신경망 학습은 일반적으로 모델 매개변수(Model Parameter), 활성화 값(Activation), 기울기(Gradient), 최적화 연산(Optimization Operation)에 FP32로 알려진 32비트 부동소수점 정밀도(32-bit Floating-Point Precision)를 사용한다. FP32는 비교적 넓은 수치 범위(Numerical Range)와 다양한 학습 작업에 충분한 정밀도(Precision)를 제공하지만 상당한 메모리 및 연산 자원(Computational Resource)을 요구한다. 혼합 정밀도 학습은 더욱 효율적인 수치 표현(Numerical Representation)을 선택적으로 도입함으로써 이러한 한계를 해결한다.

혼합 정밀도 학습에서 가장 널리 사용되는 저정밀도 형식(Lower-Precision Format)은 FP16으로 알려진 16비트 부동소수점 정밀도(16-bit Floating-Point Precision)와 BF16으로 알려진 브레인 부동소수점(Brain Floating Point)이다. 두 형식은 수치 값(Numerical Value)당 2바이트를 요구하며, 이는 FP32의 4바이트와 비교된다. 그러나 지수부(Exponent)와 가수부(Mantissa)의 구성이 크게 다르므로 수치 범위, 반올림 특성(Rounding Characteristic), 학습 안정성(Training Stability)을 유지하기 위한 요구 사항에서도 차이가 발생한다.

FP16은 5비트 지수부(Exponent)와 10비트 소수부(Fraction Field)를 제공하며, 제한된 수치 범위 내에서 비교적 높은 정밀도를 제공한다. 표현 가능한 최대 유한값(Maximum Finite Value)은 65,504이며, 충분히 작은 값은 언더플로(Underflow)에 의해 0으로 변환될 수 있다. 이러한 한계는 효과적인 매개변수 최적화(Parameter Optimization)를 위해 보존해야 하는 작은 수치 값을 기울기가 빈번하게 포함하는 역방향 전파(Backward Propagation) 과정에서 특히 중요해질 수 있다.

BF16은 8비트 지수부와 7비트 소수부를 제공하며, 소수부 정밀도(Fractional Precision)를 감소시키면서 FP32와 거의 동일한 지수 범위(Exponent Range)를 유지한다. 이러한 넓은 수치 범위는 FP16보다 기울기 언더플로(Gradient Underflow)와 오버플로(Overflow)에 대한 취약성을 감소시킨다. 따라서 BF16 학습은 일반적으로 기울기 스케일링(Gradient Scaling)을 요구하지 않지만, 감소된 정밀도로 인해 적절한 수치 안정성(Numerical Stability)에 대한 고려는 여전히 필요하다.

현대적인 하드웨어 가속기(Hardware Accelerator)는 저정밀도 행렬 연산(Lower-Precision Matrix Operation)을 효율적으로 실행하도록 설계된 특수 연산 장치(Specialized Computational Unit)를 제공하는 경우가 많다. 엔비디아 텐서 코어(NVIDIA Tensor Core)와 이와 유사한 가속 기술(Acceleration Technology)은 높은 처리량의 행렬 곱셈(High-Throughput Matrix Multiplication)과 관련 연산을 지원한다. 합성곱 계층(Convolutional Layer), 선형 변환(Linear Transformation), 어텐션 메커니즘(Attention Mechanism)을 포함하는 신경망 아키텍처(Neural Network Architecture)는 이러한 하드웨어 기능을 활용할 때 상당한 이점을 얻을 수 있다.

파이토치는 혼합 정밀도 학습의 구현을 간소화하기 위해 일반적으로 AMP로 약칭되는 자동 혼합 정밀도(Automatic Mixed Precision)를 제공한다. AMP는 장치별 실행 정책(Device-Specific Execution Policy)에 따라 지원되는 연산에 적합한 수치 정밀도(Numerical Precision)를 자동으로 결정한다. 따라서 개발자는 모든 모델 매개변수, 활성화 텐서(Activation Tensor), 중간 연산 결과(Intermediate Computational Result)를 수동으로 변환하지 않고도 기존 학습 파이프라인(Training Pipeline)에 혼합 정밀도를 도입할 수 있다.

torch.autocast() 컨텍스트 관리자(Context Manager)는 자동 정밀도 선택(Automatic Precision Selection)을 위한 주요 인터페이스(Interface)를 제공한다. 개발자는 장치 유형(Device Type)을 지정하고, 선택적으로 torch.float16 또는 torch.bfloat16과 같은 목표 수치 형식(Target Numerical Format)을 지정할 수 있다. 이러한 컨텍스트(Context) 내부에서 실행되는 연산은 각각의 연산 특성(Computational Characteristic), 하드웨어 지원(Hardware Support), 수치 안정성 요구 사항(Numerical Stability Requirement)에 따라 적절한 정밀도로 할당된다.

자동 형변환(Automatic Casting)은 모든 연산을 무분별하게 낮은 정밀도로 변환하지 않는다. 행렬 곱셈(Matrix Multiplication)과 합성곱(Convolution)과 같이 연산 집약적인 작업(Computationally Intensive Operation)은 FP16 또는 BF16으로 실행될 수 있는 반면, 수치적으로 민감한 연산(Numerically Sensitive Operation)은 FP32 정밀도를 유지할 수 있다. 이러한 선택적 실행 전략(Selective Execution Strategy)은 전체 학습 과정에서 신뢰할 수 있는 수치적 동작(Numerical Behavior)을 보존해야 하는 요구 사항과 연산 효율성(Computational Efficiency) 간의 균형을 유지한다.

일반적인 자동 혼합 정밀도 학습(Automatic Mixed Precision Training)에서 모델 매개변수는 일반적으로 FP32 형식으로 저장된 상태를 유지한다. 저정밀도 표현(Lower-Precision Representation)은 적용 가능한 연산 작업(Eligible Computational Operation)에서 선택적으로 사용되며, 매개변수 기울기(Parameter Gradient)와 최적화기 상태(Optimizer State)는 일반적으로 높은 정밀도를 유지한다. FP32 매개변수를 유지하면 반복적인 최적화 과정(Optimization Iteration)에서 반올림(Rounding)으로 인해 손실될 수 있는 작은 수치적 갱신(Numerical Update)을 보존하는 데 도움이 된다.

사용자 정의 학습 루프(Custom Training Loop)에 자동 혼합 정밀도를 통합하는 과정은 입력 텐서(Input Tensor)와 목표값(Target Value)을 선택된 연산 장치(Computational Device)로 이동시키는 단계에서 시작된다. 이후 순방향 전파(Forward Propagation)와 손실 계산(Loss Calculation)은 자동 형변환 컨텍스트(Autocast Context) 내부에서 실행된다. 역방향 전파는 일반적으로 해당 컨텍스트 외부에서 수행되며, 대응하는 순방향 연산(Forward Operation)과 자동 미분 메커니즘(Automatic Differentiation Mechanism)에 의해 결정된 수치 정밀도를 사용한다.

기울기 스케일링은 작은 기울기 값이 수치적으로 표현 불가능해질 수 있기 때문에 FP16 혼합 정밀도 학습의 중요한 구성 요소(Component)이다. 기본적인 기법은 역방향 전파를 수행하기 전에 계산된 손실(Calculated Loss)에 스케일링 계수(Scaling Factor)를 곱하는 것이다. 이를 통해 중간 기울기(Intermediate Gradient)의 크기(Magnitude)가 증가하며, 부동소수점 언더플로(Floating-Point Underflow)로 인해 중요한 기울기 정보(Gradient Information)가 소실될 가능성을 감소시킬 수 있다.

파이토치는 동적 기울기 스케일링(Dynamic Gradient Scaling)을 구현하기 위해 torch.amp.GradScaler 인터페이스를 제공한다. 각각의 최적화 반복 과정에서 scaler.scale(loss).backward()는 스케일링된 손실(Scaled Loss)을 사용하여 역방향 전파를 수행한다. scaler.step(optimizer) 연산은 필요한 경우 기울기의 스케일링을 해제하고(Unscaling), 유한하지 않은 값(Non-Finite Value)을 검사하며, 기울기가 요구되는 수치적 조건(Numerical Condition)을 충족하는 경우에만 최적화기 갱신(Optimizer Update)을 실행한다.

scaler.update() 메서드(Method)는 관찰된 기울기 동작(Gradient Behavior)에 따라 스케일링 계수를 조정한다. 유한하지 않은 기울기(Non-Finite Gradient)가 감지되면 이후의 수치적 오버플로(Numerical Overflow) 발생 가능성을 감소시키기 위해 스케일링 계수를 낮춘다. 충분한 횟수의 최적화 반복이 성공적으로 수행된 이후에는 스케일링 계수가 증가할 수 있으며, 이를 통해 학습 과정에서 더 작은 기울기를 효과적으로 보존할 수 있다.

기울기 클리핑(Gradient Clipping)은 자동 혼합 정밀도와 결합할 때 특별한 주의가 필요하다. 스케일링된 기울기(Scaled Gradient)를 직접 클리핑하면 의도한 기울기 크기가 아니라 인위적으로 증가된 수치 값에 임계값(Threshold)이 적용된다. 따라서 개발자는 기울기 클리핑 함수를 적용하기 전에 scaler.unscale\\_(optimizer)를 호출해야 하며, 이를 통해 기울기 노름 계산(Gradient Norm Calculation)과 클리핑 연산(Clipping Operation)이 적절하게 스케일링이 해제된 기울기(Unscaled Gradient)를 사용하도록 보장할 수 있다.

기울기 누적(Gradient Accumulation) 역시 혼합 정밀도 학습과 결합하여 가속기 메모리 요구량(Accelerator Memory Requirement)을 비례적으로 증가시키지 않고 유효 배치 크기(Effective Batch Size)를 확대할 수 있다. 스케일링 계수는 각 누적 구간(Accumulation Interval) 전체에서 일관되게 유지되어야 한다. 기울기 스케일링 해제(Gradient Unscaling), 최적화기 갱신, 스케일러 갱신(Scaler Update)은 각각의 개별 미니배치(Mini-Batch) 이후가 아니라 유효 배치 경계(Effective Batch Boundary)에서 수행되어야 한다.

검증 및 테스트 루프(Validation and Test Loop)는 자동 혼합 정밀도를 활용하여 순방향 실행(Forward Execution)을 가속화하고 임시 메모리 소비량(Temporary Memory Consumption)을 감소시킬 수 있다. 이러한 평가 절차(Evaluation Procedure)는 일반적으로 model.eval(), torch.no_grad() 또는 torch.inference_mode()와 적절한 자동 형변환 컨텍스트를 결합한다. 일반적인 평가 과정에서는 역방향 전파와 매개변수 최적화가 수행되지 않으므로 기울기 스케일링이 필요하지 않다.

체크포인트 관리(Checkpoint Management)는 기울기 스케일링에 의해 도입되는 추가적인 연산 상태(Computational State)를 고려해야 한다. 재개 가능한 FP16 학습 체크포인트(Resumable FP16 Training Checkpoint)를 저장할 때 개발자는 모델 매개변수, 최적화기 상태, 스케줄러 상태(Scheduler State), 학습 진행 정보(Training Progress Information)와 함께 기울기 스케일러 상태(Gradient Scaler State)를 보존해야 한다. 이러한 상태를 복원하면 중단된 학습 실험(Interrupted Training Experiment)을 재개할 때 일관된 스케일링 동작(Scaling Behavior)을 유지하는 데 도움이 된다.

혼합 정밀도 학습은 활성화 메모리 소비량(Activation Memory Consumption)을 감소시키고 더 큰 미니배치, 더 높은 입력 해상도(Input Resolution), 더욱 복잡한 신경망 아키텍처를 사용할 수 있도록 한다. 그러나 모델 매개변수, 최적화기 상태, 선택된 중간 텐서(Intermediate Tensor)가 계속해서 FP32 표현(FP32 Representation)을 사용할 수 있기 때문에 전체 메모리 절감량(Total Memory Saving)이 반드시 수치 정밀도 감소 비율에 비례하는 것은 아니다.

성능 향상(Performance Improvement)은 하드웨어 기능(Hardware Capability), 모델 아키텍처(Model Architecture), 텐서 차원(Tensor Dimension), 배치 크기(Batch Size), 연산 작업 부하(Computational Workload)에 따라 달라진다. 행렬 곱셈과 합성곱이 주요 연산을 구성하는 모델은 특수 저정밀도 가속(Specialized Lower-Precision Acceleration)의 이점을 얻는 경우가 많다. 반면 데이터 로딩(Data Loading), 저장 장치 접근(Storage Access), 메모리 전송(Memory Transfer), 지원되지 않는 연산(Unsupported Operation)에 의해 제한되는 작업 부하는 전체 학습 처리량(Training Throughput)에서 비교적 제한적인 향상만 경험할 수 있다.

혼합 정밀도 실험(Mixed Precision Experiment) 전반에서 수치 안정성을 모니터링해야 한다. 예상하지 못한 손실 변동(Unexpected Loss Fluctuation), 유한하지 않은 기울기, 건너뛴 최적화기 갱신(Skipped Optimizer Update), 저하된 검증 성능(Degraded Validation Performance)은 정밀도 관련 문제(Precision-Related Problem)를 나타낼 수 있다. 개발자는 민감한 연산 영역(Sensitive Computational Region)에 대해 자동 형변환을 선택적으로 비활성화하거나, 관련 텐서를 명시적으로 FP32로 변환하거나, 하드웨어에서 지원하는 경우 BF16을 대안으로 평가할 수 있다.

혼합 정밀도 실행(Mixed Precision Execution)은 비교 가능한 실험 조건(Experimental Condition)에서 기존 FP32 학습 기준선(FP32 Training Baseline)을 대상으로 벤치마킹(Benchmarking)해야 한다. 관련 측정 항목에는 학습 처리량, 에포크 소요 시간(Epoch Duration), 최대 가속기 메모리 소비량(Peak Accelerator Memory Consumption), 수렴 동작(Convergence Behavior), 최종 평가 지표(Final Evaluation Metric)가 포함된다. 이러한 비교를 통해 허용할 수 없는 모델 품질(Model Quality)의 저하 없이 연산 성능 향상(Computational Improvement)이 달성되었는지를 확인할 수 있다.

분산 학습(Distributed Training)은 연산 정밀도(Computation Precision)와 통신 정밀도(Communication Precision)가 반드시 동일하지 않기 때문에 추가적인 고려 사항(Additional Consideration)을 발생시킨다. 자동 혼합 정밀도만으로는 기울기 동기화(Gradient Synchronization) 또는 매개변수 통신(Parameter Communication)이 저정밀도 형식을 사용하도록 보장할 수 없다. 분산 학습 구성(Distributed Training Configuration)은 참여하는 장치 전반에서 정밀도 정책(Precision Policy), 기울기 스케일링, 통신 메커니즘(Communication Mechanism), 체크포인트 복원(Checkpoint Restoration)을 조정해야 한다.

재현 가능한 혼합 정밀도 워크플로(Reproducible Mixed Precision Workflow)는 선택된 수치 형식, 자동 형변환 구성(Automatic Casting Configuration), 기울기 스케일러 설정(Gradient Scaler Setting), 하드웨어 아키텍처(Hardware Architecture), 관련 소프트웨어 버전(Software Version)을 기록해야 한다. 부동소수점 반올림(Floating-Point Rounding), 연산 순서(Operation Ordering), 하드웨어 특화 연산 커널(Hardware-Specific Computational Kernel)의 차이는 실험 결과(Experimental Result)에 영향을 미칠 수 있다. 따라서 서로 다른 실행 환경(Execution Environment)에서 완전히 동일한 수치 결과(Numerical Outcome)가 항상 보장되는 것은 아니다.

궁극적으로 혼합 정밀도 학습은 파이토치 학습 파이프라인(PyTorch Training Pipeline)에서 연산 효율성(Computational Efficiency)과 수치 신뢰성(Numerical Reliability) 간의 중요한 균형을 확립한다. 자동 형변환, 적절한 수치 형식(Appropriate Numerical Format), 기울기 스케일링, 안정적인 최적화 절차(Stable Optimization Procedure), 체크포인트 관리, 체계적인 성능 평가(Systematic Performance Evaluation)를 결합함으로써 개발자는 연구 및 산업용 인공지능 응용 분야(Research and Industrial AI Application)에 적합한 효율적이고 확장 가능한 학습 워크플로(Efficient and Scalable Training Workflow)를 구축할 수 있다.

## 03.09 TorchMetrics and Evaluation [w/Code]

![](images/image10.png){width="7.268055555555556in" height="7.268055555555556in"}

토치메트릭스(TorchMetrics)는 파이토치 학습 파이프라인(PyTorch Training Pipeline) 내부에서 표준화되고 재사용 가능하며 확장 가능한 성능 측정 기능(Performance Measurement Capability)을 제공하도록 설계된 특화 평가 라이브러리(Specialized Evaluation Library)이다. 일반적인 머신러닝 지표(Machine Learning Metric)의 구현과 여러 미니배치(Mini-Batch)에 걸쳐 평가 통계량(Evaluation Statistics)을 누적하는 메커니즘을 제공한다. 이러한 기능은 학습(Training), 검증(Validation), 테스트(Testing) 워크플로에 일관된 성능 평가(Performance Evaluation)를 통합하는 과정을 간소화한다.

파이토치(PyTorch)는 평가 지표(Evaluation Metric)를 수동으로 구현하는 데 필요한 기본적인 연산 작업(Computational Operation)을 제공하지만, 신뢰할 수 있는 지표 구현(Metric Implementation)을 개발하는 과정에서는 상당한 복잡성(Complexity)이 발생할 수 있다. 집계 방법(Aggregation Method), 텐서 차원(Tensor Dimension), 예측 형식(Prediction Format), 분산 실행(Distributed Execution)의 차이는 일관되지 않은 결과(Inconsistent Result)를 발생시킬 수 있다. 토치메트릭스는 표준화된 인터페이스(Standardized Interface)와 재사용 가능한 지표 구성 요소(Reusable Metric Component)를 제공함으로써 이러한 문제를 해결한다.

토치메트릭스는 고수준 학습 프레임워크(High-Level Training Framework)와 독립적으로 동작하며 사용자 정의 파이토치 학습 루프(Custom PyTorch Training Loop)에 직접 통합할 수 있다. 또한 라이트닝(Lightning)과 같은 프레임워크와의 통합(Integration)을 지원하여 서로 다른 학습 환경(Training Environment)에서도 평가 구성 요소(Evaluation Component)의 일관성을 유지할 수 있도록 한다. 이러한 유연성(Flexibility)은 개발자가 지표 계산(Metric Computation)을 특정 학습 아키텍처(Training Architecture)에 강하게 결합하지 않고도 공통 평가 절차(Common Evaluation Procedure)를 확립할 수 있도록 한다.

라이브러리는 지표 계산을 위한 함수형 인터페이스(Functional Interface)와 객체 지향 인터페이스(Object-Oriented Interface)를 모두 제공한다. 함수형 인터페이스는 제공된 예측값(Prediction)과 목표값(Target)으로부터 지표 값을 직접 계산하므로 즉각적인 평가(Immediate Evaluation)에 적합하다. 객체 지향 지표 구현(Object-Oriented Metric Implementation)은 반복적인 갱신 과정에서 내부 상태(Internal State)를 유지하여 전체 데이터세트(Complete Dataset), 여러 미니배치, 분산 연산 프로세스(Distributed Computational Process)에 걸쳐 정확한 집계(Accurate Aggregation)를 수행할 수 있도록 한다.

상태 유지형 토치메트릭스 객체(Stateful TorchMetrics Object)의 기본 수명주기(Fundamental Lifecycle)는 update(), compute(), reset() 메서드(Method)로 구성된다. update() 메서드는 새로운 예측값과 목표값을 내부 지표 상태(Internal Metric State)에 반영한다. compute() 메서드는 누적된 정보(Accumulated Information)로부터 집계 결과(Aggregated Result)를 계산하며, reset() 메서드는 새로운 평가 구간(Evaluation Interval)이 시작되기 전에 저장된 상태(Stored State)를 초기화한다.

지표 초기화(Metric Initialization)는 의도한 학습 작업(Learning Task)의 특성을 반영해야 한다. 분류 지표(Classification Metric)는 작업 유형(Task Type), 클래스 개수(Number of Classes), 평균화 전략(Averaging Strategy), 결정 임계값(Decision Threshold)과 같은 구성 값(Configuration Value)을 요구할 수 있다. 회귀 지표(Regression Metric)는 일반적으로 연속적인 수치 예측값(Continuous Numerical Prediction)과 이에 대응하는 목표값을 대상으로 동작한다. 올바른 초기화(Initialization)는 평가 절차가 선택된 지표의 수학적 정의(Mathematical Definition)와 일치하도록 보장한다.

장치 관리(Device Management)는 토치메트릭스를 파이토치 워크플로(PyTorch Workflow)에 통합할 때 고려해야 하는 중요한 요소이다. 지표 객체(Metric Object)는 호환 가능한 연산 장치(Computational Device)에 위치해야 하는 내부 텐서 상태(Internal Tensor State)를 유지한다. 개발자는 to(device) 인터페이스를 사용하여 지표 객체를 이동시킬 수 있으며, 이를 통해 장치 불일치 오류(Device Mismatch Error) 또는 불필요한 데이터 전송(Data Transfer) 없이 예측값, 목표값, 누적 통계량(Accumulated Statistics)을 처리할 수 있다.

분류 평가(Classification Evaluation)는 일반적으로 정확도(Accuracy), 정밀도(Precision), 재현율(Recall), F1 점수(F1Score)와 같은 지표를 활용한다. 토치메트릭스는 이진 분류(Binary Classification), 다중 클래스 분류(Multiclass Classification), 다중 레이블 분류(Multilabel Classification)를 위한 작업 특화 구현(Task-Specific Implementation)을 제공한다. 이러한 지표는 예측 성능(Predictive Performance)의 상호 보완적인 측면을 정량화하여 개발자가 전체적인 분류 효과성(Classification Effectiveness)뿐만 아니라 위양성(False Positive)과 위음성(False Negative) 예측의 결과도 분석할 수 있도록 한다.

예측 표현(Prediction Representation)은 선택된 지표의 요구 사항(Requirement)에 부합해야 한다. 분류 모델(Classification Model)은 원시 로짓(Raw Logit), 정규화된 확률(Normalized Probability), 이산 클래스 식별자(Discrete Class Identifier)를 생성할 수 있다. 토치메트릭스는 지표 구성(Metric Configuration)에 따라 특정 예측 형식을 자동으로 처리할 수 있다. 그럼에도 불구하고 개발자는 예상 입력 차원(Expected Input Dimension), 확률 변환(Probability Transformation), 목표값 인코딩(Target Encoding), 임계값 동작(Threshold Behavior)을 명시적으로 검증해야 한다.

평균화 전략(Averaging Strategy)은 분류 지표의 해석(Interpretation)에 상당한 영향을 미친다. 마이크로 평균화(Micro Averaging)는 최종 지표를 계산하기 전에 모든 클래스의 기여도를 집계하는 반면, 매크로 평균화(Macro Averaging)는 개별 클래스의 결과에 동일한 중요도를 부여한다. 가중 평균화(Weighted Averaging)는 집계 과정에 클래스별 실제 샘플 수(Class Support)를 반영한다. 적절한 평균화 전략을 선택하는 것은 불균형 데이터세트(Imbalanced Dataset)를 평가할 때 특히 중요하다.

혼동 행렬(Confusion Matrix)은 예측 클래스(Predicted Class)와 실제 목표 클래스(Actual Target Class) 간의 관계에 대한 상세한 정보를 제공한다. 토치메트릭스는 다양한 분류 작업(Classification Task)에 대한 혼동 행렬 계산(Confusion Matrix Computation)을 지원하여 개발자가 반복적으로 발생하는 오분류 패턴(Misclassification Pattern)을 식별할 수 있도록 한다. 이러한 통계량은 전체 성능 결과(Overall Performance Result)에 가려질 수 있는 클래스별 취약점(Class-Specific Weakness)을 드러냄으로써 집계 정확도 측정(Aggregate Accuracy Measurement)을 보완한다.

임계값 독립적 분류 지표(Threshold-Independent Classification Metric)는 모델의 판별 능력(Model Discrimination Capability)에 대한 추가적인 관점을 제공한다. 수신자 조작 특성 곡선 아래 면적(Area Under the Receiver Operating Characteristic Curve)과 평균 정밀도(Average Precision)는 서로 다른 결정 임계값 전반에서 예측 순위 동작(Predictive Ranking Behavior)을 평가한다. 토치메트릭스는 전용 구현(Dedicated Implementation)을 통해 이러한 측정값을 지원하지만, 정확한 계산(Exact Computation)을 위해서는 전체 평가 구간 동안 예측값과 목표값을 유지해야 할 수 있다.

회귀 평가(Regression Evaluation)는 일반적으로 평균 절대 오차(MeanAbsoluteError), 평균 제곱 오차(MeanSquaredError), 결정계수(R2Score)를 포함한다. 이러한 지표는 평균 편차(Average Deviation), 큰 오차에 대한 민감도(Sensitivity to Larger Errors), 설명된 변동성(Explained Variability)을 포함하여 수치 예측 품질(Numerical Prediction Quality)의 서로 다른 측면을 특성화한다. 개발자는 예측 오차(Prediction Error)가 운영에 미치는 영향(Operational Consequence)과 목표 변수(Target Variable)의 수치적 특성(Numerical Characteristic)에 따라 회귀 지표를 선택해야 한다.

회귀 예측값(Regression Prediction)은 지표 계산 이전에 역정규화(Inverse Normalization) 또는 단위 변환(Unit Conversion)을 요구할 수 있다. 표준화된 목표값(Standardized Target Value)을 사용하여 학습된 모델은 원래의 물리적 측정 척도(Original Physical Measurement Scale)를 직접 나타내지 않는 출력값(Output Value)을 생성할 수 있다. 의도한 운영 단위(Operational Unit)에서 평가를 수행하면 해석 가능성(Interpretability)이 향상되고 응용 분야별 수용 기준(Application-Specific Acceptance Criterion) 및 공학적 요구 사항(Engineering Requirement)과 의미 있는 비교를 수행할 수 있다.

객체 검출 평가(Object Detection Evaluation)는 일반적인 분류 또는 회귀보다 복잡한 집계 절차(Aggregation Procedure)를 요구하는 경우가 많다. 토치메트릭스는 예측 경계 상자(Predicted Bounding Box), 신뢰도 점수(Confidence Score), 클래스 레이블(Class Label)을 실제 정답 주석(Ground-Truth Annotation)과 비교하여 평가하는 평균 정밀도의 평균(MeanAveragePrecision) 구현을 제공한다. 이러한 측정값은 교집합 대 합집합 비율(Intersection over Union) 임계값과 정밀도-재현율 관계(Precision-Recall Relationship)를 반영하여 객체 검출 성능(Detection Performance)을 체계적으로 특성화한다.

의미론적 분할 평가(Semantic Segmentation Evaluation) 역시 예측 영역(Predicted Region)과 기준 영역(Reference Region) 간의 공간적 관계(Spatial Relationship)를 고려하는 지표를 요구한다. 교집합 대 합집합 비율(Intersection over Union)과 다이스 점수(Dice Score)는 분할 품질(Segmentation Quality)을 정량화하는 데 일반적으로 사용된다. 개발자는 분할 측정값(Segmentation Measurement)이 의도한 평가 프로토콜(Evaluation Protocol)을 정확하게 반영하도록 일관된 클래스 정의(Class Definition), 배경 처리(Background Handling), 무시 대상 레이블(Ignored Label), 집계 전략(Aggregation Strategy)을 확립해야 한다.

지표 컬렉션(MetricCollection)은 여러 토치메트릭스 객체를 통합 평가 인터페이스(Unified Evaluation Interface) 내부에서 구성하기 위한 편리한 메커니즘을 제공한다. 개발자는 여러 지표를 함께 갱신하고(Update), 계산하며(Compute), 초기화할(Reset) 수 있으므로 반복적인 구현 코드(Repetitive Implementation Code)를 감소시킬 수 있다. 접두사(Prefix)와 접미사(Postfix)는 학습, 검증, 테스트와 관련된 지표 이름(Metric Name)을 구분할 수 있으며, 호환 가능한 지표 상태(Compatible Metric State)는 효율성(Efficiency)을 향상시키기 위해 연산을 공유할 수 있다.

사용자 정의 학습 루프에 통합하는 과정은 일반적으로 순방향 전파(Forward Propagation)에서 생성된 예측값을 사용하여 지표 객체를 갱신하는 작업을 포함한다. 평가에 기울기 정보(Gradient Information)가 필요하지 않은 경우 지표 갱신(Metric Update)은 일반적으로 연산 그래프로부터 분리된 텐서(Detached Tensor)를 대상으로 수행해야 한다. 선택된 보고 구간(Reporting Interval)의 종료 시점에서 compute()는 집계 결과를 생성하며, 이러한 결과는 후속 반복(Subsequent Iteration)을 위해 지표 상태를 초기화하기 전에 기록할 수 있다.

검증 및 테스트는 독립적인 지표 인스턴스(Independent Metric Instance) 또는 신중하게 분리된 지표 상태(Isolated Metric State)를 유지해야 한다. 검증 과정에서 누적된 학습 통계량(Accumulated Training Statistics)을 재사용하면 평가 결과(Evaluation Result)가 오염되고 결과 해석의 신뢰성이 저하된다. 명시적인 상태 관리(Explicit State Management)는 보고된 각각의 지표가 의도한 데이터세트, 평가 단계(Evaluation Stage), 모델 구성(Model Configuration)에만 대응하도록 보장한다.

데이터세트 수준 집계(Dataset-Level Aggregation)는 상태 유지형 지표 구현(Stateful Metric Implementation)의 주요 장점 중 하나이다. F1 점수와 평균 정밀도와 같은 지표는 일반적으로 독립적으로 계산된 미니배치 값(Mini-Batch Value)의 평균을 구하는 방식으로 정확하게 계산할 수 없다. 토치메트릭스는 최종 결과(Final Result)를 계산하기 전에 필요한 통계량 또는 예측 정보(Prediction Information)를 누적하여 데이터세트 수준 평가(Dataset-Level Evaluation)의 수학적 타당성(Mathematical Validity)을 보존하는 데 도움을 준다.

분산 평가(Distributed Evaluation)는 서로 다른 연산 프로세스(Computational Process)가 개별 데이터세트 분할 영역(Dataset Partition)을 독립적으로 평가할 수 있기 때문에 추가적인 복잡성을 발생시킨다. 토치메트릭스는 참여하는 프로세스 전반에서 지표 상태의 동기화(Synchronization)와 축약 연산(Reduction)을 지원한다. 이러한 기능은 전역적으로 집계된 측정값(Globally Aggregated Measurement)을 생성하는 데 도움이 되지만, 개발자는 여전히 중복 샘플(Duplicated Sample), 샘플러 패딩(Sampler Padding), 동기화 연산(Synchronization Operation)에 대한 일관된 참여를 고려해야 한다.

평가 지표를 선택하고 구성할 때는 메모리 소비량(Memory Consumption)을 고려해야 한다. 일부 지표는 간결한 통계 카운터(Compact Statistical Counter)를 유지하는 반면, 다른 지표는 전체 평가 데이터세트(Evaluation Dataset)에 걸쳐 예측 텐서(Prediction Tensor)와 목표값을 누적한다. 대규모 작업 부하(Large-Scale Workload)의 경우 임계값 기반 근사화(Threshold-Based Approximation), 적절한 저장 구성(Storage Configuration), 대안적인 집계 전략(Alternative Aggregation Strategy)을 활용하면 허용 가능한 측정 정확도(Measurement Accuracy)를 보존하면서 메모리 요구량(Memory Requirement)을 감소시킬 수 있다.

혼합 정밀도 평가(Mixed Precision Evaluation)는 지표 계산에 사용되는 수치 정밀도(Numerical Precision)에 대한 주의를 요구한다. 모델 추론(Model Inference)은 FP16 또는 BF16으로 실행될 수 있지만, 수치적으로 민감한 평가 연산(Sensitive Evaluation Operation)은 FP32 표현(FP32 Representation)을 사용할 때 이점을 얻을 수 있다. 예측값 또는 누적 통계량의 명시적인 형변환(Explicit Conversion)은 반올림 오차(Rounding Error)를 감소시키고 서로 다른 정밀도 구성(Precision Configuration) 전반에서 일관된 측정값(Consistent Measurement)을 유지하는 데 도움이 된다.

토치메트릭스 결과(TorchMetrics Result)는 실험 추적 시스템(Experiment Tracking System), 체크포인트 선택 메커니즘(Checkpoint Selection Mechanism), 학습률 스케줄러(Learning Rate Scheduler)와 통합할 수 있다. 집계된 지표 값(Aggregated Metric Value)은 텐서보드(TensorBoard), MLflow 또는 기타 실험 관리 도구(Experiment Management Tool)를 통해 기록할 수 있다. 일관된 지표 이름, 구성, 보고 구간을 유지하면 추적 가능성(Traceability)이 향상되고 서로 다른 학습 실험(Training Experiment) 간의 신뢰할 수 있는 비교(Reliable Comparison)를 지원할 수 있다.

사용자 정의 평가 요구 사항(Custom Evaluation Requirement)은 토치메트릭스의 Metric 기본 클래스(Metric Base Class)를 확장함으로써 해결할 수 있다. 개발자는 add_state()를 통해 내부 상태를 정의하고 적절한 update() 및 compute() 메서드를 구현한다. 필요한 경우 분산 축약 동작(Distributed Reduction Behavior)을 지정해야 하며, 운영 환경에서 사용하기 전에 알려진 예제(Known Example)와 독립적인 참조 구현(Independent Reference Implementation)을 통해 수치적 정확성(Numerical Correctness)을 검증해야 한다.

궁극적으로 토치메트릭스는 파이토치 학습 파이프라인 내부에서 표준화된 평가 기반(Standardized Evaluation Foundation)을 확립한다. 작업 특화 지표(Task-Specific Metric), 상태 유지형 집계(Stateful Aggregation), 분산 동기화(Distributed Synchronization), 재사용 가능한 지표 컬렉션(Reusable Metric Collection), 체계적인 보고 절차(Systematic Reporting Procedure)를 결합함으로써 개발자는 모델 선택(Model Selection), 성능 벤치마킹(Performance Benchmarking), 산업용 인공지능 배포(Industrial AI Deployment)를 지원하는 신뢰성 있고 재현 가능한 평가 워크플로(Reliable and Reproducible Evaluation Workflow)를 구축할 수 있다.

## 03.10 TorchScript TorchCompile and Export [w/Code]

![](images/image11.png){width="7.268055555555556in" height="7.268055555555556in"}

파이토치(PyTorch)는 신경망 모델(Neural Network Model)을 기존의 파이썬 기반 실행(Python-Based Execution)에서 최적화된 연산 표현(Optimized Computational Representation)으로 변환하기 위한 여러 메커니즘을 제공한다. 토치스크립트(TorchScript), 토치 컴파일(torch.compile), 토치 내보내기(torch.export)는 그래프 표현(Graph Representation), 실행 가속화(Execution Acceleration), 모델 이식성(Model Portability), 배포 준비(Deployment Preparation)와 관련된 서로 다른 요구 사항을 해결한다. 각각의 역할을 이해하면 개발자는 기존 모델 학습(Model Training)의 범위를 넘어서는 효율적인 워크플로(Efficient Workflow)를 구축할 수 있다.

표준 파이토치 실행(Standard PyTorch Execution)은 파이썬 명령어(Python Instruction)가 평가되는 즉시 연산 작업(Computational Operation)이 수행되는 즉시 실행 모델(Eager Execution Model)을 따른다. 이러한 접근 방식은 모델 개발(Model Development), 디버깅(Debugging), 실험(Experimentation)에 상당한 유연성(Flexibility)을 제공한다. 그러나 동적 파이썬 실행(Dynamic Python Execution)은 오버헤드(Overhead)를 발생시키고 그래프 수준 최적화(Graph-Level Optimization)의 기회를 제한할 수 있으며, 특히 모델에 많은 연산 작업이 포함된 경우 이러한 문제가 두드러질 수 있다.

연산 그래프 변환(Computational Graph Transformation)은 텐서 연산(Tensor Operation) 간의 관계를 캡처하고 이를 분석 및 최적화에 적합한 형식으로 표현함으로써 이러한 한계를 해결한다. 그래프 표현(Graph Representation)은 실행 시스템(Execution System)이 중복 연산(Redundant Operation)을 식별하고, 호환 가능한 연산(Compatible Computation)을 결합하며, 특수 실행 커널(Specialized Execution Kernel)을 생성할 수 있도록 한다. 이를 통해 얻을 수 있는 이점은 모델 특성(Model Characteristic), 하드웨어 기능(Hardware Capability), 선택된 변환 메커니즘(Transformation Mechanism)에 따라 달라진다.

토치스크립트는 기존 파이썬 모델 구현(Original Python Model Implementation)과 독립적으로 실행할 수 있는 중간 표현(Intermediate Representation)으로 파이토치 모델을 변환하기 위한 메커니즘으로 도입되었다. C++ 환경(C++ Environment)을 포함한 호환 가능한 파이토치 런타임(PyTorch Runtime)을 통해 직렬화(Serialization)와 실행(Execution)을 지원한다. 역사적으로 토치스크립트는 운영 환경 배포(Production Deployment)와 학습된 모델(Trained Model)을 비파이썬 응용 프로그램(Non-Python Application)에 통합하는 과정에서 중요한 역할을 수행해 왔다.

토치스크립트는 트레이싱(Tracing)과 스크립팅(Scripting)으로 알려진 두 가지 주요 모델 변환 접근 방식(Model Conversion Approach)을 제공한다. 트레이싱은 모델이 대표 예제 입력(Representative Example Input)을 처리할 때 실행되는 텐서 연산을 기록하는 반면, 스크립팅은 지원되는 파이썬 소스 코드(Python Source Code)를 분석하여 토치스크립트 표현(TorchScript Representation)으로 변환한다. 이러한 접근 방식은 동적 제어 흐름(Dynamic Control Flow), 입력 의존적 동작(Input-Dependent Behavior), 파이썬 언어 구성 요소(Python Language Construct)를 처리하는 방식에서 차이가 있다.

torch.jit.trace() 인터페이스(Interface)는 예제 입력 텐서(Example Input Tensor)를 사용하여 모델을 실행함으로써 연산 작업을 캡처한다. 이러한 접근 방식은 서로 다른 입력에 대해서도 연산 경로(Computational Path)가 일관되게 유지되는 아키텍처(Architecture)에 적합하다. 그러나 트레이싱은 가능한 모든 동작이 아니라 관찰된 실행 경로(Observed Execution Path)와 관련된 연산을 기록하므로 입력 의존적 조건문(Input-Dependent Conditional Statement)과 반복문(Loop)이 올바르게 표현되지 않을 수 있다.

torch.jit.script() 인터페이스는 소스 코드 분석(Source Code Analysis)을 통해 지원되는 모델 구현(Model Implementation)을 토치스크립트로 변환한다. 트레이싱과 달리 스크립팅은 입력값(Input Value)에 의존하는 특정 조건문(Conditional Statement)과 반복문을 표현할 수 있다. 그럼에도 불구하고 제한된 파이썬 언어 기능의 부분집합(Restricted Subset of Python Language Features)만 지원하므로 개발자는 호환되지 않는 모델 구성 요소(Incompatible Model Component), 데이터 구조(Data Structure), 동적 프로그래밍 패턴(Dynamic Programming Pattern)을 수정해야 할 수 있다.

토치스크립트 모델(TorchScript Model)은 torch.jit.save()를 사용하여 직렬화하고 torch.jit.load()를 통해 복원할 수 있다. 직렬화된 표현(Serialized Representation)은 연산 그래프 정보(Computational Graph Information)와 관련 모델 매개변수(Model Parameter)를 포함하므로 기존 파이썬 모델 클래스(Original Python Model Class)를 재구성하지 않고도 실행할 수 있다. 개발자는 저장된 산출물(Saved Artifact), 대상 런타임(Target Runtime), 지원되는 연산자(Supported Operator), 의도한 연산 환경(Computational Environment) 간의 호환성(Compatibility)을 여전히 보장해야 한다.

현재 토치스크립트는 주로 레거시 모델 변환 및 배포 기술(Legacy Model Transformation and Deployment Technology)로 이해해야 한다. 파이토치 공식 문서(PyTorch Documentation)는 토치스크립트를 사용 중단 예정(Deprecated) 기술로 명시하고 새로운 내보내기 중심 워크플로(Export-Oriented Workflow)에 torch.export를 사용하도록 안내한다. 기존 토치스크립트 응용 프로그램은 계속 동작할 수 있지만, 새로운 학습 및 배포 파이프라인(Training and Deployment Pipeline)을 구축하는 개발자는 레거시 호환성 요구 사항(Legacy Compatibility Requirement)과 현대적인 그래프 캡처 및 컴파일 전략(Graph Capture and Compilation Strategy)을 구분해야 한다.

torch.compile() 인터페이스는 자동화된 그래프 캡처 및 컴파일(Automated Graph Capture and Compilation)을 통해 파이토치 모델 실행(PyTorch Model Execution)을 가속화하기 위한 현대적인 접근 방식을 제공한다. 파이토치 2.0(PyTorch 2.0)에서 도입된 이 기능은 개발자가 기존 모델 구현을 비교적 제한적으로 수정하면서 최적화할 수 있도록 한다. 전통적인 모델 내보내기 메커니즘(Model Export Mechanism)과 달리 torch.compile은 주로 파이토치 환경 내부의 실행 성능(Execution Performance)을 향상시키는 데 중점을 둔다.

내부 컴파일 아키텍처(Internal Compilation Architecture)는 연산 최적화(Computational Optimization)의 서로 다른 단계를 처리하는 여러 기술을 결합한다. 토치다이나모(TorchDynamo)는 파이썬 실행 과정에서 텐서 연산 그래프(Tensor Computation Graph)를 캡처하고, AOTAutograd는 순방향 및 역방향 연산(Forward and Backward Computation)의 변환을 지원하며, 토치인덕터(TorchInductor)는 기본 컴파일 백엔드(Default Compilation Backend)로 동작한다. 이러한 구성 요소는 함께 그래프 수준 최적화와 특수 연산 코드 생성(Specialized Computational Code Generation)을 가능하게 한다.

torch.compile()을 학습 파이프라인(Training Pipeline)에 통합하는 과정은 일반적으로 학습 루프(Training Loop)를 실행하기 전에 초기화된 모델(Initialized Model)에 컴파일 인터페이스(Compilation Interface)를 적용하는 방식으로 이루어진다. 컴파일된 모델(Compiled Model)은 순방향 전파(Forward Propagation), 손실 계산(Loss Calculation), 역방향 전파(Backward Propagation), 최적화기 갱신(Optimizer Update)에 계속 참여할 수 있다. 이러한 접근 방식은 기존 파이토치 학습 절차(PyTorch Training Procedure)를 근본적으로 재구성하지 않고도 연산 가속화(Computational Acceleration)를 가능하게 한다.

컴파일(Compilation)은 최적화된 실행(Optimized Execution)이 가능해지기 전에 연산 그래프를 캡처하고 분석하며 변환해야 하므로 초기 오버헤드(Initial Overhead)를 발생시킨다. 따라서 최초의 학습 또는 추론 반복(Training or Inference Iteration)은 이후의 반복보다 상당히 많은 시간을 요구할 수 있다. 성능 벤치마킹(Performance Benchmarking)은 잘못된 비교 결과(Misleading Comparison)를 방지하기 위해 컴파일 오버헤드(Compilation Overhead), 준비 실행(Warm-Up Execution), 정상 상태 연산 처리량(Steady-State Computational Throughput)을 구분해야 한다.

그래프 단절(Graph Break)은 컴파일 시스템(Compilation System)이 현재 연산 그래프에 포함할 수 없는 연산 또는 파이썬 구성 요소를 발견할 때 발생한다. 일반적인 컴파일 설정(Compilation Setting)에서는 다른 그래프를 캡처하기 전에 실행이 일시적으로 즉시 실행 모드(Eager Mode)로 전환될 수 있다. 과도한 그래프 단절(Excessive Graph Break)은 최적화 기회(Optimization Opportunity)를 감소시킬 수 있으므로 사용 가능한 컴파일 진단(Compilation Diagnostics) 및 프로파일링 도구(Profiling Tool)를 통해 조사해야 한다.

입력 형상 가변성(Input Shape Variability)은 텐서 차원(Tensor Dimension)의 변화가 그래프 캡처 과정에서 확립된 가정(Assumption)을 무효화할 수 있기 때문에 컴파일 효율성(Compilation Efficiency)에 영향을 미칠 수 있다. 파이토치는 동적 형상 처리(Dynamic Shape Handling)를 지원하지만 특정 작업 부하(Workload)는 여전히 재컴파일(Recompilation)을 유발할 수 있다. 개발자는 동적 실행(Dynamic Execution)이 허용할 수 없는 컴파일 오버헤드를 발생시키는지 판단하기 위해 대표적인 배치 크기(Batch Size), 시퀀스 길이(Sequence Length), 입력 해상도(Input Resolution)를 평가해야 한다.

torch.compile() 인터페이스는 컴파일 백엔드(Compilation Backend), 최적화 모드(Optimization Mode), 동적 형상 동작(Dynamic Shape Behavior), 전체 그래프 캡처 요구 사항(Full-Graph Capture Requirement)을 선택하기 위한 구성 옵션(Configuration Option)을 제공한다. 서로 다른 구성은 실행 속도(Execution Speed), 런타임 오버헤드 감소(Reduced Runtime Overhead), 컴파일 효율성을 우선시할 수 있다. 단일 컴파일 구성(Compilation Configuration)이 모든 모델에 최적이라고 가정하기보다는 작업 부하별 벤치마킹(Workload-Specific Benchmarking)을 통해 적절한 설정을 선택해야 한다.

컴파일된 모델의 성능(Compiled Model Performance)은 대표적인 연산 작업 부하(Representative Computational Workload)와 필요한 경우 동기화된 시간 측정(Synchronized Timing Measurement)을 사용하여 평가해야 한다. 관련 지표에는 학습 처리량(Training Throughput), 추론 지연시간(Inference Latency), 가속기 메모리 소비량(Accelerator Memory Consumption), 컴파일 소요 시간(Compilation Duration), 수치적 일관성(Numerical Consistency)이 포함된다. 컴파일은 적합한 아키텍처에서 상당한 성능 향상(Performance Improvement)을 제공할 수 있지만 모든 모델과 하드웨어 구성(Hardware Configuration)에서 성능 향상이 보장되는 것은 아니다.

torch.export() 인터페이스는 내보낸 프로그램 표현(ExportedProgram Representation)을 생성함으로써 모델 그래프 캡처(Model Graph Capture)와 이식성 요구 사항(Portability Requirement)을 해결한다. 주로 실행을 최적화하는 torch.compile과 달리 torch.export는 입력에 대한 명시적인 가정(Explicit Assumption)을 포함하는 구조화된 연산 그래프(Structured Computational Graph)로 모델을 캡처한다. 이러한 표현은 후속 변환(Subsequent Transformation), 분석(Analysis), 배포 중심 처리(Deployment-Oriented Processing)를 위한 기반(Foundation)을 제공한다.

ExportedProgram은 정규화된 연산 그래프(Normalized Computational Graph), 모델 상태 정보(Model State Information), 그래프 시그니처(Graph Signature), 관련 입력 제약 조건(Input Constraint)을 포함한다. 캡처된 그래프(Captured Graph)는 일반적으로 임의의 파이썬 실행(Arbitrary Python Execution)이 아니라 표준화된 연산자(Standardized Operator)를 사용하여 텐서 연산을 표현한다. 이러한 구조화된 표현(Structured Representation)은 후속 처리 시스템(Downstream System)이 전체 기존 파이썬 구현에 의존하지 않고 모델 동작(Model Behavior)을 분석하고 변환을 적용할 수 있도록 한다.

모델 내보내기(Model Export)는 일반적으로 예상되는 실행 인터페이스(Expected Execution Interface)를 설명하는 초기화된 모델과 대표 예제 입력을 요구한다. 개발자는 내보내기를 수행하기 전에 의도한 모델 모드(Model Mode), 입력 데이터 유형(Input Data Type), 텐서 차원, 출력 구조(Output Structure)를 확립해야 한다. 추론(Inference)을 목적으로 하는 모델은 일반적으로 평가 모드(Evaluation Mode)로 설정하여 드롭아웃(Dropout)과 배치 정규화(Batch Normalization)가 적절한 동작을 나타내도록 해야 한다.

동적 입력 차원(Dynamic Input Dimension)은 torch.export.export()의 dynamic_shapes 구성을 통해 지정할 수 있다. 이러한 기능은 내보낸 그래프(Exported Graph)가 단일 예제 형상(Example Shape)으로 제한되지 않고 텐서 차원 간에 정의된 범위(Defined Range) 또는 관계(Relationship)를 지원할 수 있도록 한다. 그럼에도 불구하고 내보낸 프로그램(Exported Program)은 기록된 제약 조건(Recorded Constraint)을 충족해야 하며, 지원되지 않는 입력 구성(Unsupported Input Configuration)은 실행 실패(Execution Failure)를 발생시킬 수 있다.

ExportedProgram 산출물(ExportedProgram Artifact)은 torch.export.save()를 사용하여 직렬화하고 torch.export.load()를 통해 복원할 수 있다. 이러한 산출물은 호환 가능한 내보내기 기반 워크플로(Export-Based Workflow)를 위한 재사용 가능한 표현(Reusable Representation)을 제공하지만 자동으로 독립 실행형 응용 프로그램(Standalone Executable Application)을 구성하는 것은 아니다. 추가적인 저수준 표현 변환(Lowering), 런타임 통합(Runtime Integration), 백엔드 특화 컴파일(Backend-Specific Compilation)이 필요할 수 있으며, 파이토치 버전 간 호환성(Cross-Version Compatibility)을 명시적으로 검증해야 한다.

내보내기 중심 워크플로는 엑시큐토치(ExecuTorch), ONNX 내보내기(ONNX Export), 사전 컴파일 시스템(Ahead-of-Time Compilation System)과 같은 후속 기술(Downstream Technology)을 지원할 수 있다. 각각의 배포 경로(Deployment Pathway)는 지원되는 연산자, 수치 형식(Numerical Format), 메모리 관리(Memory Management), 하드웨어 호환성(Hardware Compatibility)에 관한 고유한 요구 사항을 부과한다. 개발자는 적절한 그래프 변환(Graph Transformation)과 모델 변환 전략(Model Conversion Strategy)을 결정하기 전에 대상 실행 환경(Target Execution Environment)을 선택해야 한다.

모델 변환(Model Transformation)은 체계적인 정확성 검증(Systematic Correctness Verification)을 수반해야 한다. 즉시 실행(Eager Execution)에서 생성된 출력값(Output Value)은 대표 입력(Representative Input)을 사용하여 컴파일된 표현(Compiled Representation), 스크립팅된 표현(Scripted Representation), 트레이싱된 표현(Traced Representation), 내보낸 표현(Exported Representation)에서 생성된 결과와 비교해야 한다. 변환된 모델(Transformed Model)을 운영 환경에 적용하기 전에 수치 허용 오차(Numerical Tolerance), 동적 입력 동작(Dynamic Input Behavior), 작업 특화 평가 지표(Task-Specific Evaluation Metric), 운영 성능 요구 사항(Operational Performance Requirement)을 검토해야 한다.

궁극적으로 토치스크립트(TorchScript), 토치 컴파일(torch.compile), 토치 내보내기(torch.export)는 파이토치 모델을 기존 즉시 실행의 범위를 넘어 확장하기 위한 서로 다른 접근 방식을 나타낸다. 토치스크립트는 주로 레거시 호환성(Legacy Compatibility)을 처리하고, torch.compile은 실행 최적화(Execution Optimization)에 중점을 두며, torch.export는 현대적인 그래프 기반 배포 워크플로(Graph-Based Deployment Workflow)를 위한 구조화된 기반(Structured Foundation)을 확립한다. 적절한 메커니즘을 선택하려면 연산 효율성(Computational Efficiency), 이식성(Portability), 수치 신뢰성(Numerical Reliability), 장기적인 유지보수성(Long-Term Maintainability) 간의 균형을 고려해야 한다.
