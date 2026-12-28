**Volume 16. Framework Based Workflows**

# 04. JAX Flax Training Pipelines

## 04.00 JAX and Flax Overview

![](images/image1.png){width="7.268055555555556in" height="7.268055555555556in"}

JAX와 Flax는 고성능 기계학습(Machine Learning) 및 딥러닝(Deep Learning) 시스템을 개발하기 위한 강력한 프레임워크 생태계(Framework Ecosystem)를 제공한다. JAX는 수치 연산(Numerical Computation), 자동 미분(Automatic Differentiation), 함수 변환(Function Transformation), 하드웨어 가속(Hardware Acceleration)에 중점을 두며, Flax는 신경망 개발(Neural Network Development)을 위한 구조화된 추상화(Structured Abstraction)를 제공한다. 두 기술은 유연하고 확장 가능하며 계산 효율적인 AI 학습 워크플로우(AI Training Workflow)를 지원한다.

사전에 정의된 신경망 구성 요소(Neural Network Component)를 주로 강조하는 기존 딥러닝 프레임워크(Deep Learning Framework)와 달리, JAX는 조합 가능한 수학적 변환(Composable Mathematical Transformation)을 중심으로 설계되었다. 개발자는 Python을 사용하여 수치 함수를 정의하고 미분(Differentiation), 컴파일(Compilation), 벡터화(Vectorization), 병렬 실행(Parallel Execution)을 가능하게 하는 변환을 적용한다. 이러한 접근 방식은 고급 기계학습 알고리즘(Advanced Machine Learning Algorithm)을 구현할 때 높은 유연성을 제공한다.

JAX는 일반적으로 jax.numpy로 불러오는 JAX NumPy를 통해 NumPy 호환 프로그래밍 인터페이스(NumPy-Compatible Programming Interface)를 제공한다. NumPy에 익숙한 개발자는 유사한 구문을 사용하여 행렬 곱셈(Matrix Multiplication), 텐서 조작(Tensor Manipulation), 브로드캐스팅(Broadcasting), 통계 계산(Statistical Computation), 수치 연산을 수행할 수 있다. 그러나 JAX 배열(JAX Array)은 가속기 장치(Accelerator Device)에 배치될 수 있으며, 호환되는 연산을 컴파일하여 실행 효율성(Execution Efficiency)을 향상시킬 수 있다.

JAX의 연산 아키텍처(Computational Architecture)는 지원되는 하드웨어 플랫폼(Hardware Platform)에 맞게 수치 연산을 최적화하는 XLA와 같은 컴파일러 기술(Compiler Technology)을 기반으로 한다. 컴파일을 통해 연산 융합(Operation Fusion), 중간 메모리 할당(Intermediate Memory Allocation) 감소, 연산 실행 최적화(Computational Execution Optimization)가 가능하다. 이러한 아키텍처는 JAX 애플리케이션이 중앙처리장치(CPU), 그래픽처리장치(GPU), 텐서처리장치(TPU)를 활용할 수 있도록 지원한다.

함수형 프로그래밍(Functional Programming)은 JAX의 핵심 설계 원칙(Design Principle)이다. 함수는 일반적으로 제어되지 않는 외부 상태(External State)나 부수 효과(Side Effect)에 의존하지 않고 명시적인 입력(Explicit Input)을 기반으로 출력을 생성해야 한다. 따라서 모델 매개변수(Model Parameter), 최적화기 상태(Optimizer State), 난수 생성기 키(Random Number Generator Key)를 연산 함수 사이에서 명시적으로 전달할 수 있으며, 이를 통해 학습 동작(Training Behavior)의 분석, 변환 및 재현이 용이해진다.

JAX 배열은 불변성(Immutability)을 가지므로 기존의 제자리 할당(In-Place Assignment)을 통해 값을 직접 변경할 수 없다. 대신 갱신 연산(Update Operation)은 새로운 논리적 배열 값(Logical Array Value)을 반환하면서 컴파일러가 내부 메모리 사용량(Memory Usage)을 최적화할 수 있도록 한다. 이러한 설계는 예측 가능한 연산 동작(Predictable Computational Behavior)을 지원하고, 특히 병렬 실행과 분산 실행(Distributed Execution) 과정에서 공유 가변 상태(Shared Mutable State)와 관련된 복잡성을 감소시킨다.

자동 미분(Automatic Differentiation)은 JAX의 핵심 기능 중 하나이다. grad 변환(grad Transformation)은 선택된 입력 인수(Input Argument)에 대한 스칼라값 함수(Scalar-Valued Function)의 기울기(Gradient)를 계산한다. 추가적인 변환 기능은 야코비안 행렬(Jacobian Matrix), 헤시안 행렬(Hessian Matrix), 고차 미분(Higher-Order Derivative)을 지원한다. 이러한 기능을 통해 개발자는 사용자 정의 최적화 목적함수(Custom Optimization Objective), 과학적 시뮬레이션(Scientific Simulation), 고급 신경망 학습 알고리즘(Neural Network Training Algorithm)을 구현할 수 있다.

적시 컴파일(Just-in-Time Compilation, JIT)은 JAX 함수를 최적화된 실행 가능 연산(Executable Computation)으로 변환한다. jit 변환(jit Transformation)은 호환되는 Python 함수를 추적(Tracing)하고 선택된 하드웨어 백엔드(Hardware Backend)에 맞게 수치 연산을 컴파일한다. 초기 컴파일 과정에서는 추가적인 오버헤드(Overhead)가 발생하지만, 연산 작업 부하(Computational Workload)의 입력 형상(Input Shape)과 데이터 유형(Data Type)이 안정적으로 유지되는 경우 반복 실행을 통해 상당한 성능 향상(Performance Improvement)을 얻을 수 있다.

자동 벡터화(Automatic Vectorization)는 JAX가 제공하는 또 다른 중요한 기능이다. vmap 변환(vmap Transformation)은 개별 샘플(Individual Sample)을 처리하도록 설계된 함수를 지정된 배열 차원(Array Dimension)에 걸쳐 여러 샘플을 처리하는 함수로 변환한다. 이를 통해 수동으로 작성해야 하는 배치 처리 반복문(Batch Processing Loop)을 줄이고, 배치 추론(Batch Inference), 병렬 시뮬레이션(Parallel Simulation), 기울기 계산(Gradient Computation), 기계학습 실험(Machine Learning Experiment)을 효율적으로 구현할 수 있다.

다중 장치 연산(Multi-Device Computation)은 이러한 변환 원리를 여러 가속기 장치로 확장한다. pmap 변환(pmap Transformation)은 여러 장치에서 병렬 실행을 지원하며, 샤딩 기반 접근 방식(Sharding-Based Approach)은 분산 배열(Distributed Array)과 연산 배치(Computational Placement)를 더욱 유연하게 제어할 수 있도록 한다. 이러한 메커니즘(Mechanism)은 적절한 통신 전략(Communication Strategy)과 결합하여 데이터 병렬화(Data Parallelism), 모델 병렬화(Model Parallelism), 대규모 학습(Large-Scale Training)을 지원한다.

Flax는 신경망 개발을 위한 상위 수준 추상화(High-Level Abstraction)를 제공함으로써 JAX를 보완한다. Flax에는 재사용 가능한 신경망 계층(Reusable Neural Network Layer), 매개변수 초기화 메커니즘(Parameter Initialization Mechanism), 모델 구성 기능(Model Composition Facility), 상태 관리 유틸리티(State Management Utility)가 포함된다. 개발자는 JAX의 변환 기능을 유지하면서 단순한 다층 퍼셉트론(Multilayer Perceptron)부터 합성곱 신경망(Convolutional Neural Network)과 대규모 트랜스포머 모델(Transformer Model)에 이르는 다양한 아키텍처를 구축할 수 있다.

Flax는 Linen과 NNX를 포함한 다양한 프로그래밍 인터페이스(Programming Interface)를 지원한다. Linen은 함수형 모델 적용(Functional Model Application)과 명시적 변수 컬렉션(Explicit Variable Collection)을 강조하는 반면, NNX는 모델 구성(Model Construction)과 상태 관리(State Management)를 위한 객체 지향 접근 방식(Object-Oriented Approach)을 제공한다. 두 인터페이스 모두 JAX 연산과 통합되므로 개발자는 아키텍처 요구사항(Architectural Requirement)과 선호하는 개발 워크플로우(Development Workflow)에 적합한 모델링 추상화(Modeling Abstraction)를 선택할 수 있다.

JAX와 Flax 생태계에서 최적화(Optimization)는 일반적으로 Optax를 사용하여 구현된다. Optax는 조합 가능한 기울기 변환(Composable Gradient Transformation), 최적화 알고리즘(Optimization Algorithm), 학습률 스케줄(Learning Rate Schedule), 기울기 클리핑(Gradient Clipping), 정규화 메커니즘(Regularization Mechanism)을 제공한다. 함수형 아키텍처(Functional Architecture)를 통해 최적화기 상태와 매개변수 갱신(Parameter Update)을 명시적으로 관리할 수 있으며, 최적화 로직(Optimization Logic)을 모델 정의(Model Definition)와 긴밀하게 결합하지 않고도 사용자 정의 학습 전략(Custom Training Strategy)을 지원한다.

일반적인 JAX 및 Flax 학습 파이프라인(Training Pipeline)은 환경 구성(Environment Configuration), 가속기 검증(Accelerator Verification), 데이터셋 준비(Dataset Preparation), 모델 정의, 매개변수 초기화(Parameter Initialization)로 시작한다. 이후 학습 과정에서는 예측값(Prediction)을 평가하고, 손실(Loss)을 계산하며, 기울기를 산출하고 최적화기 갱신(Optimizer Update)을 적용한다. 학습 신뢰성(Training Reliability)을 유지하고 모델 선택(Model Selection)을 지원하기 위해 검증(Validation), 평가지표 집계(Metric Aggregation), 체크포인트 저장(Checkpointing), 실험 추적(Experiment Tracking)이 통합된다.

학습 상태 관리(Training State Management)는 모델 매개변수, 최적화기 상태, 난수 키(Random Key), 보조 모델 변수(Auxiliary Model Variable)가 학습 과정에서 지속적으로 변화할 수 있기 때문에 특히 중요하다. Flax의 학습 유틸리티(Training Utility)와 Orbax와 같은 체크포인트 저장 라이브러리(Checkpointing Library)는 이러한 구성 요소를 체계적으로 관리하고 보존하도록 지원한다. 완전한 체크포인트 관리(Checkpoint Management)는 중단된 학습의 복구(Training Recovery), 재현 가능한 실험(Reproducible Experimentation), 모델 복원(Model Restoration), 후속 추론 워크플로우(Inference Workflow)를 지원한다.

JAX의 난수 생성(Random Number Generation)은 명시적인 키 기반 접근 방식(Explicit Key-Based Approach)을 따른다. 난수 키는 초기 시드(Initial Seed)로부터 생성되며, 독립적인 난수 연산(Random Operation)이 필요할 때마다 분할(Splitting)하거나 파생(Derivation)한다. 이러한 메커니즘은 제어 가능한 매개변수 초기화, 드롭아웃(Dropout), 확률적 데이터 증강(Stochastic Data Augmentation), 분산 무작위 샘플링(Distributed Random Sampling)을 지원한다. 그러나 동일한 시드만으로 모든 하드웨어 및 소프트웨어 구성에서 동일한 결과가 보장되는 것은 아니다.

이미지 분류(Image Classification)는 JAX와 Flax의 학습 워크플로우를 이해하기 위한 실용적인 응용 분야(Application Domain)이다. 이미지 배치(Image Batch)는 합성곱 기반 또는 어텐션 기반 아키텍처(Attention-Based Architecture)를 통해 처리되며, 분류 손실(Classification Loss)은 자동으로 미분된다. 트랜스포머 워크플로우(Transformer Workflow)는 이러한 원리를 시퀀스 처리(Sequence Processing), 임베딩 표현(Embedding Representation), 어텐션 메커니즘(Attention Mechanism), 언어 모델링(Language Modeling), 대규모 기반 모델 개발(Large-Scale Foundation Model Development)로 확장한다.

이러한 장점에도 불구하고 JAX와 Flax는 컴파일 오버헤드(Compilation Overhead), 동적 입력 형상(Dynamic Input Shape), 가속기 메모리 관리(Accelerator Memory Management), 분산 통신(Distributed Communication), 변환된 함수의 디버깅(Debugging)과 관련된 공학적 과제(Engineering Challenge)를 수반한다. 개발자는 성능을 평가할 때 추적 동작(Tracing Behavior), 비동기 실행(Asynchronous Execution), 하드웨어 동기화(Hardware Synchronization)를 이해해야 한다. 프레임워크 선택(Framework Selection)에서는 생태계 성숙도(Ecosystem Maturity), 배포 요구사항(Deployment Requirement), 개발팀의 전문성(Team Expertise)도 고려해야 한다.

궁극적으로 JAX와 Flax는 변환 지향적 AI 학습 파이프라인(Transformation-Oriented AI Training Pipeline)을 구축하기 위한 모듈형 기반(Modular Foundation)을 확립한다. 함수형 연산(Functional Computation), 자동 미분, 컴파일러 최적화(Compiler Optimization), 신경망 추상화(Neural Network Abstraction), 분산 실행의 통합은 실험적 연구(Experimental Research)와 확장 가능한 공학적 개발(Scalable Engineering)을 모두 지원한다. 이러한 원리를 이해함으로써 개발자는 효율적이고 재현 가능하며 확장 가능한 기계학습 시스템(Machine Learning System)을 구현할 수 있다.

## 04.01 JAX Installation and Device Check [w/Code]

![](images/image2.png){width="7.268055555555556in" height="7.268055555555556in"}

JAX 설치(Installation)와 연산 장치 검증(Computational Device Verification)은 신뢰할 수 있는 JAX/Flax 학습 파이프라인(Training Pipeline)의 기술적 기반을 확립하는 과정이다. 기존의 수치 연산 환경(Numerical Computing Environment)과 달리 JAX는 CPU, GPU, TPU에서 배열 연산(Array Operations), 자동 미분(Automatic Differentiation), 컴파일러 기반 실행(Compiler-based Execution)을 결합한다. 올바르게 구성된 환경은 이후의 모델 개발 및 최적화 워크플로우(Optimization Workflow)가 효율적으로 동작하도록 지원한다.

JAX 설치는 대상 연산 환경(Target Computing Environment)에 대한 평가부터 시작해야 한다. 설치 방법을 선택하기 전에 운영체제(Operating System), Python 버전, 프로세서 아키텍처(Processor Architecture), 가속기 유형(Accelerator Type), 가용 메모리(Available Memory), 드라이버 호환성(Driver Compatibility)을 고려해야 한다. CPU 기반 개발 워크스테이션에 적합한 구성은 GPU 가속 학습(GPU-accelerated Training)이나 대규모 TPU 실행을 위해 설계된 구성과 상당한 차이가 있을 수 있다.

격리된 Python 환경(Isolated Python Environment)을 생성하는 것은 JAX 개발에서 권장되는 방법이다. Python 가상 환경(Virtual Environment)과 Conda 환경은 프로젝트별 의존성(Project-specific Dependencies)을 다른 애플리케이션과 독립적으로 관리할 수 있도록 한다. 환경 격리(Environment Isolation)는 패키지 충돌(Package Conflict)을 줄이고 문제 해결(Troubleshooting)을 단순화하며, 동일한 학습 파이프라인을 개발 워크스테이션, 연구 서버, 클라우드 인프라(Cloud Infrastructure) 간에 이전할 때 재현성(Reproducibility)을 지원한다.

JAX 소프트웨어 생태계(Software Ecosystem)는 상호 연결된 여러 구성 요소로 이루어진다. jax 패키지는 Python 수준의 수치 연산(Numerical Operations), 함수 변환(Function Transformation), 자동 미분(Automatic Differentiation), 장치 관리 인터페이스(Device Management Interface)를 제공한다. jaxlib 패키지는 이러한 연산을 실행하는 데 필요한 컴파일된 런타임 구성 요소(Compiled Runtime Components)를 제공한다. 가속기별 플러그인(Accelerator-specific Plugin)과 런타임 라이브러리(Runtime Library)는 호환되는 하드웨어 플랫폼에 대한 추가적인 지원을 제공한다.

CPU 기반 개발에서는 일반적으로 python -m pip install -U jax 명령어를 사용하여 JAX를 설치할 수 있다. 이러한 설치 방식은 배열 연산(Array Operations)을 학습하고, 수학적 함수(Mathematical Function)를 검증하며, 소규모 신경망(Neural Network)을 개발하기 위한 실용적인 출발점을 제공한다. CPU 실행(CPU Execution)은 가속기별 성능 고려 사항과 하드웨어 의존성(Hardware Dependencies)을 도입하기 전에 기능적 정확성(Functional Correctness)을 디버깅하는 데 특히 유용하다.

GPU 설치(GPU Installation)는 하드웨어와 소프트웨어 간의 호환성(Compatibility)에 더욱 세심한 주의가 필요하다. NVIDIA GPU 환경은 호환되는 그래픽 드라이버(Graphics Driver), CUDA 런타임 라이브러리(CUDA Runtime Library), 가속기별 JAX 패키지에 의존한다. 선택한 JAX 릴리스(Release)에 따라 CUDA 의존성은 Python 패키지를 통해 설치하거나 기존 시스템에 설치된 구성 요소를 활용할 수 있다. 이러한 접근 방식은 호환성 요구사항(Compatibility Requirements)을 충분히 이해하지 않은 상태에서 혼용해서는 안 된다.

예를 들어, CUDA 12 설치 옵션(Installation Extra)을 지원하는 JAX 릴리스는 python -m pip install -U "jax[cuda12]" 명령어를 사용하여 설치할 수 있다. 그러나 지원되는 CUDA 버전, 최소 드라이버 요구사항(Minimum Driver Requirements), 하드웨어 호환성(Hardware Compatibility)은 릴리스에 따라 변경될 수 있다. 특히 공유형 운영 인프라(Shared Production Infrastructure)를 구성할 때는 특정 가속기 패키지를 선택하기 전에 공식 JAX 설치 문서(Official JAX Installation Documentation)를 확인해야 한다.

운영체제 호환성(Operating System Compatibility) 역시 중요한 고려 사항이다. Linux는 GPU 드라이버, 수치 연산 라이브러리(Numerical Computing Library), 분산 컴퓨팅 환경(Distributed Computing Environment)에 대한 확립된 지원을 제공하기 때문에 가속기 기반 JAX 학습에 널리 사용된다. Windows 사용자는 네이티브 가속기 지원(Native Accelerator Support)이 제공되지 않거나 제한적인 경우 Linux용 Windows 하위 시스템(Windows Subsystem for Linux, WSL)을 고려할 수 있다. 설치 절차는 항상 선택한 백엔드(Backend)의 지원 상태를 반영해야 한다.

TPU 기반 환경(TPU-based Environment)은 텐서 처리 장치(Tensor Processing Unit, TPU)와 통신할 수 있는 호환 런타임(Compatible Runtime)을 필요로 한다. 클라우드 TPU 인프라(Cloud TPU Infrastructure)는 일반적으로 특화된 시스템 구성(System Configuration)과 설치 절차(Installation Procedure)를 제공한다. TPU 장치가 존재한다는 사실만으로 정상적인 실행이 보장되지는 않는다. JAX 런타임, TPU 라이브러리, 운영 환경(Operating Environment), 자원 할당(Resource Allocation)이 상호 호환되는 하나의 연산 시스템(Computational System)으로 동작해야 하기 때문이다.

JAX를 설치한 이후에는 신경망 학습 환경(Neural Network Training Environment)을 구축하기 위해 Flax와 Optax를 도입할 수 있다. Flax는 모델 구성(Model Construction)과 매개변수 관리(Parameter Management)를 위한 추상화(Abstraction)를 제공하며, Optax는 기울기 변환(Gradient Transformation)과 최적화 알고리즘(Optimization Algorithm)을 제공한다. 이러한 라이브러리를 호환되는 버전으로 설치하면 모델 정의(Model Definition), 학습 상태 관리(Training State Management), 매개변수 갱신(Parameter Update), 이후의 체크포인트 워크플로우(Checkpointing Workflow)를 위한 환경이 준비된다.

초기 검증 절차(Initial Verification Procedure)에서는 Python이 JAX, Flax, Optax를 정상적으로 불러올 수 있는지 확인해야 한다. 또한 기준 구성(Reference Configuration)을 확립하기 위해 패키지 버전(Package Version)을 기록해야 한다. 패키지를 성공적으로 불러왔다는 것은 필수 의존성(Essential Dependencies)이 정상적으로 로드될 수 있음을 의미하지만, 의도한 가속기를 사용할 수 있다는 사실까지 입증하지는 않는다. 따라서 장치 탐색(Device Discovery)은 별도의 검증 단계(Verification Stage)로 수행해야 한다.

JAX는 선택된 백엔드에서 노출되는 연산 장치(Computational Device)를 식별하기 위해 jax.devices() 함수를 제공한다. 이 함수의 출력에는 사용 가능한 CPU, GPU 또는 TPU를 나타내는 장치 객체(Device Object)가 포함된다. 엔지니어는 보고된 플랫폼(Platform), 장치 식별자(Device Identifier), 장치 수(Device Count)를 확인하여 런타임이 예상된 하드웨어를 인식하는지 판단해야 한다. 예상과 달리 CPU만 표시되는 결과는 가속기 초기화(Accelerator Initialization) 또는 호환성 문제(Compatibility Issue)를 나타낼 수 있다.

jax.default_backend() 함수는 기본 연산 실행(Default Computational Execution)을 위해 선택된 백엔드를 식별한다. 이러한 정보는 가속기 기반 학습(Accelerator-based Training)이 예상되는 경우 특히 중요하다. GPU 가속(GPU Acceleration)을 사용할 수 없는 상황에서도 학습 스크립트(Training Script)는 CPU에서 정상적으로 실행될 수 있다. 선택된 백엔드를 명시적으로 검증하면 의도하지 않은 CPU 실행으로 인해 잘못된 성능 측정(Performance Measurement) 결과가 발생하거나 학습 시간이 과도하게 증가하는 것을 방지할 수 있다.

장치 열거(Device Enumeration)에서는 전역적으로 사용 가능한 장치(Globally Available Devices)와 현재 프로세스에서 접근할 수 있는 장치(Locally Accessible Devices)를 구분해야 한다. jax.device_count() 함수는 선택된 백엔드가 인식하는 전체 장치 수를 반환하며, jax.local_device_count() 함수는 현재 프로세스에서 접근할 수 있는 장치 수를 반환한다. 이러한 구분은 학습 워크플로우가 단일 워크스테이션(Single Workstation)에서 분산 다중 호스트 인프라(Distributed Multi-host Infrastructure)로 확장될 때 필수적이다.

하드웨어 인식(Hardware Recognition) 이후에는 실제 연산 테스트(Computational Test)를 수행해야 한다. jax.numpy를 사용하여 소규모 배열(Small Array)을 생성하고 행렬 곱셈(Matrix Multiplication)을 실행하는 것은 수치 연산 실행(Numerical Execution)을 초기 검증하는 효과적인 방법이다. 결과 배열(Resulting Array)의 devices() 메서드를 통해 데이터가 어느 장치에 위치하는지 확인할 수 있다. 이러한 절차는 단순한 패키지 불러오기(Package Import)나 하드웨어 열거(Hardware Enumeration)보다 가속기 기능(Accelerator Functionality)에 대한 더욱 확실한 검증 근거를 제공한다.

JAX는 연산이 완료될 때까지 즉시 대기하지 않고 연산 작업을 제출하기 위해 비동기 디스패치(Asynchronous Dispatch)를 자주 사용한다. 따라서 실행 완료(Execution Completion)를 검증하거나 연산 성능(Computational Performance)을 측정할 때는 block_until_ready() 메서드를 사용해야 한다. 동기화(Synchronization)가 이루어지지 않으면 기록된 실행 시간이 가속기에서 수행된 실제 수치 연산 시간보다 연산 작업을 전달하는 디스패치 시간(Dispatch Time)을 주로 반영할 수 있다.

기본 설치 테스트(Basic Installation Test)에서는 자동 미분(Automatic Differentiation)과 적시 컴파일(Just-in-Time Compilation, JIT)도 검증해야 한다. 간단한 미분 가능 함수(Differentiable Function)에 jax.grad를 적용하면 기울기 변환(Gradient Transformation)이 정상적으로 동작하는지 확인할 수 있다. 동일한 함수를 jax.jit를 통해 실행하면 컴파일 경로(Compilation Pathway)를 검증할 수 있다. 이러한 검사는 이후의 신경망 학습 워크플로우에 필요한 기본 연산(Fundamental Operations)을 해당 환경이 지원한다는 초기 검증 근거를 제공한다.

JIT 컴파일된 함수(JIT-compiled Function)의 최초 실행은 컴파일 과정에서 초기 오버헤드(Initial Overhead)가 발생하기 때문에 이후의 실행보다 상당히 많은 시간이 필요할 수 있다. 호환되는 입력 시그니처(Input Signature)를 사용하는 후속 호출(Subsequent Call)은 이미 컴파일된 연산(Compiled Computation)을 재사용할 수 있다. 설치 검증 과정에서는 정상적인 컴파일러 동작(Compiler Behavior)을 가속기 성능 문제로 잘못 해석하지 않도록 컴파일 지연 시간(Compilation Latency)과 정상 상태 실행 시간(Steady-state Execution Time)을 구분해야 한다.

GPU 메모리 관리(GPU Memory Management)는 장치 검증의 또 다른 중요한 요소이다. JAX는 가속기 연산이 시작될 때 GPU 메모리의 상당 부분을 사전 할당(Preallocation)할 수 있다. 사전 할당은 메모리 단편화(Memory Fragmentation)와 할당 오버헤드(Allocation Overhead)를 줄일 수 있지만, 공유 시스템(Shared System)에서는 자원 충돌(Resource Conflict)을 발생시킬 수 있다. 엔지니어는 연산 집약적인 학습 작업(Computationally Intensive Training Job)을 시작하기 전에 가용 메모리를 확인하고 런타임의 메모리 할당 동작(Memory Allocation Behavior)을 이해해야 한다.

XLA_PYTHON_CLIENT_PREALLOCATE 및 XLA_PYTHON_CLIENT_MEM_FRACTION과 같은 환경 변수(Environment Variable)는 지원되는 구성에서 GPU 메모리 할당 동작을 제어하는 데 활용할 수 있다. 마찬가지로 CUDA_VISIBLE_DEVICES는 특정 프로세스에 노출되는 NVIDIA GPU를 제한할 수 있다. 이러한 설정은 백엔드 초기화(Backend Initialization) 이전에 구성하고 신중하게 문서화해야 한다. 해당 설정이 자원 가용성(Resource Availability), 실행 동작(Execution Behavior), 실험 재현성(Experimental Reproducibility)에 영향을 미칠 수 있기 때문이다.

다중 장치 검증(Multi-device Verification)에서는 의도한 모든 가속기가 인식되고 실제 연산을 수행할 수 있는지 확인해야 한다. 여러 GPU가 탐지되었다는 사실만으로 분산 학습(Distributed Training)이나 집단 통신(Collective Communication)이 정상적으로 동작한다는 것이 입증되지는 않는다. 병렬 변환(Parallel Transformation), 장치 메시(Device Mesh), 배열 샤딩 전략(Array Sharding Strategy)을 도입하기 전에 개별 장치 실행(Individual Device Execution), 메모리 가용성(Memory Availability), 통신 호환성(Communication Compatibility), 프로세스 구성(Process Configuration)을 검증해야 한다.

설치 문제 해결(Installation Troubleshooting)은 기반 하드웨어에서 애플리케이션 환경(Application Environment)으로 이어지는 체계적인 절차를 따라야 한다. 엔지니어는 운영체제의 하드웨어 인식(Operating System Recognition), 드라이버 기능(Driver Functionality), Python 인터프리터 선택(Python Interpreter Selection), 패키지 호환성(Package Compatibility), 백엔드 초기화(Backend Initialization), 수치 연산 실행(Numerical Execution)을 순차적으로 검증해야 한다. NVIDIA 시스템에서는 nvidia-smi와 같은 유틸리티(Utility)를 통해 JAX 런타임과 독립적으로 유용한 하드웨어 및 드라이버 정보를 확인할 수 있다.

재현 가능한 설치(Reproducible Installation)를 위해서는 JAX 버전만 문서화하는 것이 아니라 전체 소프트웨어 및 하드웨어 구성(Software and Hardware Configuration)을 기록해야 한다. Python, jaxlib, Flax, Optax, 가속기 플러그인(Accelerator Plugin), 운영체제 버전(Operating System Version), 드라이버 정보(Driver Information), 장치 사양(Device Specification)을 보존해야 한다. 의존성 잠금 파일(Dependency Lock File)과 컨테이너 이미지(Container Image)는 개발, 평가, 운영 시스템 전반에서 일관된 환경 재구성(Environment Reconstruction)을 추가적으로 지원할 수 있다.

궁극적으로 JAX 설치와 장치 검증은 학습 파이프라인 내의 공식적인 인수 검증 단계(Formal Acceptance Stage)로 다루어야 한다. 필수 의존성이 정상적으로 로드되고, 예상된 장치가 인식되며, 수치 연산이 성공적으로 완료되고, 컴파일(Compilation)과 미분(Differentiation)이 의도한 방식으로 동작할 때 해당 환경을 정상적으로 운영 가능한 상태(Operational State)로 판단할 수 있다. 이렇게 검증된 기반은 이후의 함수형 프로그래밍(Functional Programming), Flax 모델링(Flax Modeling), 최적화(Optimization), 다중 장치 학습 워크플로우(Multi-device Training Workflow)를 안정적으로 지원한다.

## 04.02 JAX Array and Functional Style [w/Code]

![](images/image3.png){width="7.268055555555556in" height="7.268055555555556in"}

JAX 배열(JAX Array)과 함수형 프로그래밍(Functional Programming)은 JAX 기반 머신러닝 워크플로우(Machine Learning Workflow)의 연산 기반을 형성한다. JAX는 NumPy와 매우 유사한 수치 연산 인터페이스(Numerical Interface)를 제공하지만, 실행 모델(Execution Model)은 불변 데이터(Immutable Data), 조합 가능한 함수 변환(Composable Function Transformation), 하드웨어 독립적 연산(Hardware-independent Computation)을 강조한다. 이러한 특성을 이해하는 것은 JAX와 Flax를 활용하여 효율적이고 예측 가능하며 확장 가능한 학습 파이프라인(Training Pipeline)을 구축하는 데 필수적이다.

JAX의 기본 데이터 구조(Data Structure)는 JAX 런타임(Runtime)에서 관리하는 다차원 수치 데이터(Multidimensional Numerical Data)를 표현하는 jax.Array이다. JAX 배열은 배열의 형태(Shape), 수치 데이터 유형(Numerical Data Type), 장치 배치(Device Placement)에 대한 정보를 포함한다. 기존의 NumPy 배열과 달리 JAX 배열은 가속기 장치(Accelerator Device)에 직접 위치할 수 있으며, 통합 프로그래밍 인터페이스(Unified Programming Interface)를 유지하면서 여러 연산 장치(Computational Device)에 분산될 수도 있다.

jax.numpy 모듈은 표준 NumPy에서 제공하는 기능과 매우 유사한 수치 연산(Numerical Operations)을 제공한다. 배열 생성(Array Creation), 인덱싱(Indexing), 형태 변경(Reshaping), 브로드캐스팅(Broadcasting), 행렬 곱셈(Matrix Multiplication), 수학적 변환(Mathematical Transformation)을 위한 함수들은 익숙한 사용 규칙을 따른다. 따라서 개발자는 기존의 다양한 수치 연산 알고리즘(Numerical Algorithm)을 JAX에 적용하면서 자동 미분(Automatic Differentiation), 컴파일(Compilation), 가속기 기반 실행(Accelerator-based Execution)의 이점을 활용할 수 있다.

JAX에서 배열을 생성할 때는 일반적으로 jax.numpy.array(), jax.numpy.zeros(), jax.numpy.ones(), jax.numpy.arange()와 같은 함수를 사용한다. 이러한 함수들은 이후의 수학적 연산(Mathematical Operations)에 적합한 수치 데이터 구조(Numerical Data Structure)를 생성한다. 초기화(Initialization) 과정에서 배열 형태(Array Shape)와 데이터 유형(Data Type)을 명시적으로 지정하면 예측 가능한 연산 동작(Computational Behavior)을 확립하고 모델 학습 중에 발생할 수 있는 예상치 못한 메모리 소비(Memory Consumption)나 수치적 불일치(Numerical Inconsistency)를 방지하는 데 도움이 된다.

JAX 배열과 기존 NumPy 배열의 근본적인 차이점은 불변성(Immutability)이다. JAX 배열이 생성되면 기존의 제자리 할당(In-place Assignment) 방식을 통해 배열의 내용을 직접 수정할 수 없다. 대신 연산은 갱신된 값(Updated Value)을 표현하는 새로운 배열을 생성한다. 이러한 설계는 함수형 프로그래밍 원칙(Functional Programming Principles)을 지원하며, 컴파일러(Compiler)가 기존 데이터에 대한 숨겨진 변경에 의존하지 않고 연산 의존성(Computational Dependencies)을 분석할 수 있도록 한다.

JAX는 인덱스 기반 갱신(Indexed Update)을 함수형 방식으로 표현하기 위해 array.at 인터페이스를 제공한다. 예를 들어, x.at[i].set(value)는 갱신된 요소를 포함하는 배열을 반환하며, x.at[i].add(value)는 인덱스 기반 덧셈(Indexed Addition)을 표현한다. 원본 배열(Original Array)은 논리적으로 변경되지 않는다. 적절한 컴파일 조건(Compilation Conditions)에서는 JAX가 이러한 함수형 갱신(Functional Update)의 관찰 가능한 의미론(Observable Semantics)을 위반하지 않으면서 효율적인 메모리 연산(Memory Operations)으로 최적화할 수 있다.

불변성(Immutability)이 모든 배열 연산에서 반드시 기반 데이터(Underlying Data)의 완전한 물리적 복사본(Physical Copy)을 생성한다는 의미는 아니다. JAX 컴파일러는 변수 수명(Variable Lifetime), 메모리 의존성(Memory Dependencies), 버퍼 재사용(Buffer Reuse) 가능성을 분석할 수 있다. 결과적으로 함수형 표현식(Functional Expression)은 효율적인 하드웨어 명령어(Hardware Instruction)로 변환될 수 있다. 개발자는 불변 배열(Immutable Array)의 논리적 동작과 런타임이 수행하는 물리적 메모리 관리(Physical Memory Management)를 구분해야 한다.

JAX의 함수형 프로그래밍은 순수 함수(Pure Function)의 구성을 강조한다. 순수 함수는 명시적 입력(Explicit Input)에 의해서만 결정되는 출력을 생성하며, 관찰 가능한 부수 효과(Observable Side Effect)를 발생시키지 않는다. 따라서 모델 매개변수(Model Parameter), 입력 배치(Input Batch), 난수 키(Random Key), 연산 상태(Computational State)는 함수에 직접 전달되어야 한다. 이러한 접근 방식은 다양한 실행 환경(Execution Environment)에서 연산 동작을 더욱 쉽게 분석하고, 테스트하고, 미분하고, 컴파일하며, 재현할 수 있도록 한다.

부수 효과(Side Effect)는 함수가 외부 변수(External Variable)를 수정하거나, 공유 객체(Shared Object)를 변경하거나, 제어되지 않는 입출력 연산(Input/Output Operations)을 수행하거나, 숨겨진 가변 상태(Hidden Mutable State)에 의존할 때 발생한다. 이러한 동작은 함수가 일반적인 Python 함수와 다른 방식으로 추적(Tracing), 컴파일(Compilation), 실행(Execution)될 수 있기 때문에 JAX 변환(JAX Transformation)을 방해할 수 있다. 학습 파이프라인은 수치 연산과 로깅(Logging), 시각화(Visualization), 파일 관리(File Management) 등의 외부 활동을 분리해야 한다.

명시적 상태 관리(Explicit State Management)는 신경망 학습(Neural Network Training)에서 특히 중요하다. 함수형 학습 단계(Functional Training Step)는 모델 매개변수를 내부적으로 수정하는 대신 현재 매개변수(Current Parameter), 최적화기 상태(Optimizer State), 입력 데이터(Input Data)를 전달받고 갱신된 값을 반환한다. 이러한 구조는 연속적인 학습 반복(Training Iteration) 사이의 관계를 명확하게 확립하며, 체크포인트 관리(Checkpointing), 디버깅(Debugging), 분산 실행(Distributed Execution)을 위한 신뢰할 수 있는 기반을 제공한다.

JAX는 파이트리(PyTree)라고 알려진 메커니즘을 통해 구조화된 배열 집합(Structured Collection of Arrays)을 표현한다. 파이트리는 리프 노드(Leaf Node)와 딕셔너리(Dictionary), 리스트(List), 튜플(Tuple) 등의 지원되는 컨테이너(Container)를 포함하는 중첩 데이터 구조(Nested Data Structure)이다. 모델 매개변수, 최적화기 상태, 학습 구성(Training Configuration)은 호환되는 파이트리로 구성될 수 있으며, 이를 통해 JAX 변환은 복잡한 수치 값 집합(Numerical Value Collection) 전체에 걸쳐 체계적으로 동작할 수 있다.

jax.tree.map() 함수는 개발자가 호환되는 파이트리의 대응하는 리프 노드(Corresponding Leaf Node)에 연산을 적용할 수 있도록 한다. 이러한 메커니즘은 매개변수 초기화(Parameter Initialization), 기울기 처리(Gradient Processing), 수치 검증(Numerical Validation), 여러 모델 구성 요소(Model Component)를 포함하는 변환에 유용하다. 파이트리 기반 구성(PyTree-based Organization)은 복잡한 매개변수 구조(Parameter Structure)를 수동으로 순회해야 하는 필요성을 줄이고 다양한 신경망 아키텍처(Neural Network Architecture)에서 재사용 가능한 구현(Reusable Implementation)을 지원한다.

JAX의 난수 생성(Random Number Generation)은 명시적인 함수형 접근 방식(Explicit Functional Approach)을 따른다. 숨겨진 전역 난수 생성기(Global Random Number Generator)에 주로 의존하는 라이브러리와 달리 JAX는 무작위성(Randomness)을 표현하기 위해 의사 난수 생성기 키(Pseudorandom Number Generator Key, PRNG Key)를 사용한다. 키는 jax.random.key()를 사용하여 초기화할 수 있으며, 이후의 난수 연산(Random Operations)은 해당 키를 명시적 인수(Explicit Argument)로 전달받는다. 이러한 설계는 확률적 연산(Stochastic Computation)에 대한 제어와 실험 재현성(Experimental Reproducibility)을 향상시킨다.

jax.random.split() 함수는 기존 키(Existing Key)로부터 추가적인 난수 키를 파생시킨다. 매개변수 초기화(Parameter Initialization), 드롭아웃(Dropout), 데이터 증강(Data Augmentation), 무작위 샘플링(Random Sampling) 등의 개별 확률적 연산(Stochastic Operations)에는 독립적인 키(Independent Key)를 할당해야 한다. 동일한 키를 의도하지 않게 재사용하면 반복적인 난수 값(Random Value)이나 바람직하지 않은 의존성(Undesirable Dependencies)이 발생할 수 있다. 따라서 신중한 키 관리(Key Management)는 함수형 학습 파이프라인에서 필수적인 책임이다.

수치 데이터 유형(Numerical Data Type) 역시 JAX 배열의 동작에 영향을 미친다. JAX는 일반적으로 구성 시스템(Configuration System)을 통해 64비트 지원(64-bit Support)을 명시적으로 활성화하지 않는 한 32비트 수치 정밀도(32-bit Numerical Precision)를 기본값으로 사용한다. 개발자는 연산 정확성(Computational Accuracy), 가속기 성능 및 기능(Accelerator Capabilities), 메모리 요구사항(Memory Requirements)을 기반으로 적절한 데이터 유형을 선택해야 한다. 과학적 컴퓨팅(Scientific Computing)과 딥러닝 애플리케이션(Deep Learning Application)은 상당히 다른 수치 정밀도 전략(Numerical Precision Strategy)을 요구할 수 있다.

배열 브로드캐스팅(Array Broadcasting)은 JAX가 서로 다르지만 호환되는 형태(Compatible Shape)를 가진 배열 사이에서 연산을 수행할 수 있도록 한다. 이러한 메커니즘은 편향 덧셈(Bias Addition), 정규화(Normalization), 특성 스케일링(Feature Scaling), 배치 처리(Batch Processing)와 관련된 수학적 표현식(Mathematical Expression)을 단순화한다. 그러나 의도하지 않은 브로드캐스팅(Unintended Broadcasting)은 잘못된 결과나 예상보다 큰 중간 배열(Intermediate Array)을 생성할 수 있다. 따라서 재사용 가능한 모델 구성 요소와 수치 함수를 구현할 때는 명시적인 형태 검증(Explicit Shape Validation)이 중요하다.

대규모 수치 연산 작업(Numerical Workload)을 표현할 때는 일반적으로 Python 수준의 반복문(Python-level Loop)보다 벡터화된 배열 연산(Vectorized Array Operations)이 선호된다. 요소별 산술 연산(Elementwise Arithmetic), 행렬 곱셈(Matrix Multiplication), 축소 연산(Reduction)과 같은 연산은 연산 구조(Computational Structure)를 JAX 컴파일러에 노출한다. 이를 통해 지원되는 하드웨어에서 최적화(Optimization)와 병렬 실행(Parallel Execution)이 가능해진다. 효율적인 함수형 구현(Functional Implementation)은 수학적 관계(Mathematical Relationship)를 개별 스칼라 연산(Scalar Operation)으로 불필요하게 분해하기보다 직접적으로 표현해야 한다.

JAX 함수 변환(Function Transformation)은 수치 연산을 분석하고 그 동작에 대한 중간 표현(Intermediate Representation, IR)을 구성하는 추적(Tracing)이라는 과정에 의존한다. 추적 과정에서 함수 인수(Function Argument)는 구체적인 수치 값(Concrete Numerical Value)이 아니라 형태와 데이터 유형에 대한 정보를 포함하는 추상 값(Abstract Value)으로 표현될 수 있다. 이러한 차이를 이해하면 개발자는 변환된 함수(Transformed Function) 내부에서 사용할 수 없는 런타임 값(Runtime Value)에 의존하는 Python 연산을 피할 수 있다.

제어 흐름(Control Flow)은 함수형 JAX 프로그램을 개발할 때 특별한 주의가 필요하다. 일반적인 Python 조건문(Conditional Statement)과 반복문(Loop)은 동작이 정적 정보(Static Information)에 의존하는 경우 적합할 수 있다. 실행이 추적된 수치 값(Traced Numerical Value)에 의존하는 경우에는 jax.lax.cond(), jax.lax.scan(), jax.lax.while_loop()와 같은 JAX 제어 흐름 기본 연산(Control Flow Primitive)이 동적 연산 동작(Dynamic Computational Behavior)을 표현하기 위한 변환 호환 대안(Transformation-compatible Alternative)을 제공한다.

일관된 배열 형태(Consistent Array Shape)는 컴파일된 함수가 일반적으로 특정 입력 시그니처(Input Signature)에 맞추어 특수화(Specialization)되기 때문에 컴파일러 기반 실행(Compiler-based Execution)에 유리하다. 배치 차원(Batch Dimension), 데이터 유형(Data Type), 정적 인수(Static Argument)가 빈번하게 변경되면 추가적인 컴파일(Additional Compilation)이 발생할 수 있다. 따라서 학습 파이프라인은 가능한 한 안정적인 입력 구조(Stable Input Structure)를 유지하면서 적절한 패딩(Padding)이나 마스킹(Masking) 전략을 통해 가변 길이 시퀀스(Variable-length Sequence)와 불완전한 배치(Incomplete Batch)를 명시적으로 처리해야 한다.

장치 배치(Device Placement)는 JAX 배열의 또 다른 중요한 특성이다. jax.device_put() 함수는 수치 데이터를 지정된 연산 장치(Specified Computational Device) 또는 호환되는 샤딩 구성(Sharding Configuration)으로 전송할 수 있도록 한다. 반대로 jax.device_get() 함수는 데이터를 호스트(Host)로 가져온다. 호스트 메모리(Host Memory)와 가속기 메모리(Accelerator Memory) 사이의 불필요한 데이터 전송(Data Transfer)은 상당한 오버헤드(Overhead)를 발생시키고 전체 학습 처리량(Training Throughput)을 감소시킬 수 있다.

함수형 프로그래밍 모델(Functional Programming Model)은 자동 미분(Automatic Differentiation)의 기반도 확립한다. 손실 함수(Loss Function)는 모델 매개변수와 입력 데이터를 전달받아 배열 연산을 수행하고 스칼라 목적 함수 값(Scalar Objective Value)을 반환할 수 있다. 이후 JAX는 수동 미분 구현(Manual Derivative Implementation) 없이 기울기(Gradient)를 계산하도록 해당 함수를 변환할 수 있다. 손실 함수를 순수 함수로 유지하고 의존성을 명시적으로 표현하면 미분(Differentiation) 및 컴파일(Compilation)과의 호환성이 향상된다.

함수형 배열 프로그래밍(Functional Array Programming)은 Flax 모델 개발(Flax Model Development)과 Optax 최적화 워크플로우(Optax Optimization Workflow)로 자연스럽게 확장된다. 모델 적용(Model Application), 손실 계산(Loss Calculation), 기울기 계산(Gradient Computation), 매개변수 갱신(Parameter Update)은 명시적인 수치 상태(Explicit Numerical State)에 대해 동작하는 조합 가능한 함수(Composable Function)로 표현할 수 있다. 이러한 분리(Separation)는 개별 구성 요소를 완전한 학습 파이프라인에 통합하기 전에 독립적으로 테스트할 수 있도록 한다.

궁극적으로 효과적인 JAX 프로그래밍(JAX Programming)은 NumPy와 유사한 문법에 익숙해지는 것 이상의 이해를 요구한다. 개발자는 불변 배열(Immutable Array), 순수 함수(Pure Function), 명시적 상태(Explicit State), 난수 키 관리(Random Key Management), 파이트리(PyTree), 추적(Tracing), 수치 정밀도(Numerical Precision), 장치 배치(Device Placement)를 이해해야 한다. 이러한 원칙들은 이후의 함수 변환(Function Transformation), Flax 모델 구성(Flax Model Construction), 최적화(Optimization), 체크포인트 관리(Checkpointing), 확장 가능한 다중 장치 학습 워크플로우(Scalable Multi-device Learning Workflow)를 위한 견고한 기반을 확립한다.

## 04.03 jit grad vmap pmap Basics [w/Code]

![](images/image4.png){width="7.268055555555556in" height="7.268055555555556in"}

JAX의 기본 연산 기능(Fundamental Computational Capabilities)은 수치 함수(Numerical Function)의 실행, 미분, 벡터화, 연산 장치 간 분산 방식을 변경하는 함수 변환(Function Transformation)을 중심으로 구성된다. 널리 알려진 네 가지 변환인 jit, grad, vmap, pmap은 효율적인 머신러닝 워크플로우(Machine Learning Workflow)를 위한 필수 구성 요소(Building Block)를 제공한다. 이러한 변환의 조합(Composition)을 통해 개발자는 비교적 단순한 수치 함수로부터 확장 가능한 학습 파이프라인(Scalable Training Pipeline)을 구축할 수 있다.

미분(Differentiation), 배치 처리(Batching), 병렬 실행(Parallel Execution)을 위해 별도의 구현이 필요한 기존 프로그래밍 접근 방식(Conventional Programming Approach)과 달리 JAX는 기존 함수로부터 이러한 기능을 파생시킬 수 있도록 한다. 개발자는 익숙한 배열 연산(Array Operations)을 사용하여 수학적 연산(Mathematical Computation)을 정의한 후 실행 요구사항(Execution Requirements)에 따라 함수 변환을 적용할 수 있다. 이러한 연산 로직(Computational Logic)과 실행 전략(Execution Strategy)의 분리는 모듈성(Modularity), 유지보수성(Maintainability), 코드 재사용성(Code Reusability)을 향상시킨다.

jax.jit 변환은 호환되는 Python 함수를 최적화된 실행 가능 연산(Optimized Executable Computation)으로 변환하는 적시 컴파일(Just-in-Time Compilation, JIT)을 구현한다. jax.jit를 사용하여 함수를 변환하면 JAX는 해당 함수의 수치 연산(Numerical Operations)을 추적(Tracing)하고 중간 표현(Intermediate Representation, IR)을 구성한다. 이러한 표현은 컴파일러 인프라(Compiler Infrastructure)를 통해 처리되어 선택된 CPU, GPU 또는 TPU 백엔드(Backend)에 적합한 효율적인 실행 코드(Execution Code)를 생성한다.

JIT 컴파일의 기본적인 예시는 수치 함수를 정의하고 compiled_function = jax.jit(function)을 사용하여 컴파일된 대응 함수(Compiled Counterpart)를 생성하는 것이다. 컴파일된 함수(Compiled Function)는 이후 원본 함수(Original Function)와 유사한 방식으로 배열을 입력받을 수 있다. 수학적 결과(Mathematical Result)는 일반적으로 수치 정밀도 한계(Numerical Precision Limit) 내에서 동일해야 하지만, 컴파일된 구현(Compiled Implementation)은 상당히 향상된 연산 효율성(Computational Efficiency)을 달성할 수 있다.

JIT 컴파일은 최적화된 실행(Optimized Execution)이 시작되기 전에 함수를 추적하고 컴파일해야 하므로 초기 오버헤드(Initial Overhead)를 발생시킨다. 호환되는 입력 시그니처(Input Signature)를 사용하는 후속 호출(Subsequent Call)은 컴파일된 실행 객체(Compiled Executable)를 재사용할 수 있다. 따라서 성능 측정(Performance Measurement)에서는 초기 컴파일 지연 시간(Initial Compilation Latency)과 정상 상태 실행 시간(Steady-state Execution Time)을 구분해야 한다. 비동기적으로 디스패치된 연산(Asynchronously Dispatched Computation)을 측정할 때는 block_until_ready()를 통한 동기화(Synchronization)도 필요하다.

컴파일 동작(Compilation Behavior)은 배열 형태(Array Shape), 수치 데이터 유형(Numerical Data Type), 정적 인수(Static Argument)와 같은 특성에 의존한다. 이러한 특성이 변경되면 재컴파일(Recompilation)이 발생하고 실행 오버헤드(Execution Overhead)가 증가할 수 있다. 따라서 일관된 배치 차원(Consistent Batch Dimension)과 예측 가능한 입력 구조(Predictable Input Structure)를 유지하는 것은 반복적인 학습 연산(Repeated Training Operations)에 유리하다. 과도한 재컴파일(Excessive Recompilation)은 JIT 컴파일의 실질적인 성능 이점(Performance Advantage)을 크게 감소시킬 수 있다.

jax.grad 변환은 스칼라 값(Scalar Value)을 반환하는 함수에 대한 자동 미분(Automatic Differentiation)을 제공한다. 개발자는 매개변수 기울기(Parameter Gradient)에 대한 수학적 표현식을 수동으로 유도하는 대신 미분 가능 함수(Differentiable Function)를 도함수(Derivative)를 계산하는 또 다른 함수로 변환할 수 있다. 이러한 기능은 기울기 기반 최적화(Gradient-based Optimization), 신경망 학습(Neural Network Training), 과학적 컴퓨팅(Scientific Computing), 다양한 수치 최적화 애플리케이션(Numerical Optimization Application)의 핵심 기반이다.

예를 들어, f(x) = x²로 정의된 스칼라 함수(Scalar Function)는 gradient_function = jax.grad(f)를 사용하여 변환할 수 있다. 변환된 함수(Transformed Function)에 부동소수점 값(Floating-point Value)인 3을 입력하면 도함수 값으로 6이 반환된다. 다차원 배열(Multidimensional Array)과 구조화된 모델 매개변수(Structured Model Parameter)를 포함하는 더욱 복잡한 함수도 해당 연산이 자동 미분을 지원한다면 동일한 개념적 메커니즘(Conceptual Mechanism)을 사용하여 미분할 수 있다.

기본적으로 jax.grad는 함수의 첫 번째 위치 인수(First Positional Argument)에 대해 미분을 수행한다. argnums 매개변수는 개발자가 미분 대상이 되는 다른 인수(Alternative Argument) 또는 여러 인수(Multiple Arguments)를 선택할 수 있도록 한다. 이러한 유연성(Flexibility)은 손실 함수(Loss Function)가 모델 매개변수(Model Parameter), 입력 데이터(Input Data), 추가적인 구성 값(Configuration Value)을 전달받지만 학습 가능한 매개변수(Trainable Parameter)에 대해서만 기울기를 계산해야 하는 경우 특히 유용하다.

jax.value_and_grad 변환은 원본 스칼라 함수 값(Original Scalar Function Value)과 해당 기울기(Gradient)를 함께 반환함으로써 자동 미분 기능을 확장한다. 신경망 학습에서는 이를 통해 한 번의 변환된 함수 호출(Transformed Function Call)로 손실 값(Loss Value)과 매개변수 기울기를 모두 얻을 수 있다. 이러한 출력을 결합하면 학습 단계 구현(Training Step Implementation)이 단순화되며, 목적 함수(Objective Function)를 별도로 평가하지 않고도 효율적인 최적화(Efficient Optimization)를 수행할 수 있다.

JAX는 기울기 변환(Gradient Transformation)의 조합을 통해 고차 미분(Higher-order Differentiation)도 지원한다. 적절한 기울기 함수(Gradient Function)에 jax.grad를 적용하면 고차 도함수(Higher-order Derivative)를 계산할 수 있다. jax.jacfwd, jax.jacrev, jax.hessian과 같은 추가적인 변환은 야코비안(Jacobian)과 헤시안(Hessian) 구조를 계산하는 메커니즘을 제공하며, 이는 고급 최적화(Advanced Optimization) 및 과학적 머신러닝 워크플로우(Scientific Machine Learning Workflow)에 유용하다.

jax.vmap 변환은 개별 입력(Individual Input)을 처리하도록 설계된 함수를 입력 배치(Input Batch) 전체에서 동작하도록 확장함으로써 자동 벡터화(Automatic Vectorization)를 제공한다. 개발자는 Python 반복문(Python Loop)을 사용하여 샘플을 명시적으로 순회하는 대신 vmap을 적용하여 매핑된 배열 차원(Mapped Array Dimension)을 도입할 수 있다. 이러한 접근 방식은 배치 지향 연산(Batch-oriented Computation)을 단순화하면서 벡터화된 수치 연산(Vectorized Numerical Operations)을 통한 효율적인 실행 가능성을 제공한다.

예를 들어, 단일 특성 벡터(Single Feature Vector)를 처리하는 함수는 batched_function = jax.vmap(function)을 사용하여 변환할 수 있다. 결과 함수(Resulting Function)는 특성 벡터 배치(Batch of Feature Vectors)를 처리하고 각각에 대응하는 출력(Corresponding Output)을 반환할 수 있다. JAX는 호환되는 연산(Compatible Operations) 전체에 걸쳐 매핑된 차원(Mapped Dimension)을 자동으로 전파함으로써 배치 처리(Batch Processing)를 위해 수학적 표현식(Mathematical Expression)을 수동으로 다시 작성해야 하는 필요성을 줄인다.

in_axes와 out_axes 매개변수는 벡터화(Vectorization)가 함수의 입력과 출력에 적용되는 방식을 제어한다. in_axes 값이 0이면 첫 번째 차원(Leading Dimension)이 매핑 대상임을 의미하며, None은 해당 인수가 매핑된 평가(Mapped Evaluation) 전체에서 공유된다는 것을 의미한다. 이러한 구분은 학습 또는 추론 배치(Inference Batch) 내의 여러 독립적인 입력 샘플(Independent Input Sample)에 동일한 모델 매개변수를 적용할 때 유용하다.

자동 벡터화(Automatic Vectorization)는 여러 물리적 장치(Physical Device)에 연산을 분산하는 것과 동일하지 않다. vmap 변환은 논리적 배치 차원(Logical Batch Dimension)을 도입하고 효율적인 배열 수준 연산(Array-level Computation)을 가능하게 하지만, 각 샘플을 개별 GPU 또는 TPU에 독립적으로 할당하지는 않는다. 실제 실행(Actual Execution)은 장치 배치(Device Placement), 컴파일 결정(Compilation Decision), 명시적으로 구성된 샤딩(Sharding) 또는 병렬 실행 전략(Parallel Execution Strategy)에 따라 달라진다.

jax.pmap 변환은 여러 장치에서 병렬 연산(Parallel Computation)을 표현하기 위한 전통적인 메커니즘을 제공한다. 이 변환은 입력 축(Input Axis)에 대해 함수를 매핑하면서 대응하는 함수 인스턴스(Function Instance)를 각각의 참여 장치(Participating Device)에서 실행한다. 이러한 접근 방식은 모델 매개변수가 복제(Replication)되고 학습 배치(Training Batch)의 서로 다른 부분이 독립적으로 처리되는 데이터 병렬 신경망 학습(Data-parallel Neural Network Training)에 널리 활용되어 왔다.

pmap을 적용하기 전에 개발자는 jax.local_device_count()를 사용하여 사용 가능한 로컬 장치 수(Local Device Count)를 확인해야 한다. 일반적인 단일 호스트 데이터 병렬 구성(Single-host Data-parallel Configuration)에서 매핑된 입력 차원(Mapped Input Dimension)은 참여 장치의 수에 대응한다. 전역 학습 배치(Global Training Batch)는 장치별 배치(Device-specific Batch)로 재구성될 수 있으며, 이를 통해 각 가속기(Accelerator)는 자신에게 할당된 작업 부하(Workload)의 일부를 처리할 수 있다.

병렬 학습(Parallel Training)에서는 일관된 모델 갱신(Model Update)을 유지하기 위해 장치 간 조정(Device Coordination)이 필요하다. JAX는 이름이 지정된 병렬 축(Named Parallel Axis) 전체에서 수치 값을 집계(Aggregation)하기 위해 jax.lax.pmean() 및 jax.lax.psum()과 같은 집단 통신 연산(Collective Communication Operations)을 제공한다. 데이터 병렬 학습(Data-parallel Training)에서는 로컬 배치 크기(Local Batch Size)와 손실 정규화(Loss Normalization)가 적절하게 구성된 경우 장치 간 기울기를 평균화함으로써 복제된 모델 매개변수(Replicated Model Parameter)가 일관된 갱신을 수행하도록 할 수 있다.

연산 워크플로우(Computational Workflow)를 설계할 때는 vmap과 pmap의 차이를 이해하는 것이 중요하다. vmap은 주로 배열 차원(Array Dimension)에 대한 자동 벡터화를 표현하는 반면, pmap은 참여 장치 전체에 걸친 매핑 실행(Mapped Execution)을 표현한다. 현대적인 JAX 워크플로우는 더욱 유연한 병렬 연산을 위해 명시적 샤딩(Explicit Sharding), 장치 메시(Device Mesh), shard_map도 제공한다. 따라서 pmap은 유일한 다중 장치 실행 메커니즘(Multi-device Execution Mechanism)이 아니라 이미 확립된 접근 방식(Established Approach)으로 이해해야 한다.

JAX의 가장 강력한 특성 중 하나는 변환의 조합 가능성(Composability)이다. 기울기 함수는 jax.jit(jax.grad(function))을 사용하여 컴파일할 수 있으며, 벡터화된 함수(Vectorized Function)는 jax.jit(jax.vmap(function))을 사용하여 컴파일할 수 있다. 이러한 조합은 미분, 배치 처리, 최적화된 실행을 원래의 수학적 구현(Mathematical Implementation)과 독립적으로 표현할 수 있도록 한다. 다만 변환 순서(Transformation Order)는 연산의 의미론(Semantics)과 성능(Performance)에 영향을 미칠 수 있다.

실제 Flax 학습 파이프라인(Flax Training Pipeline)에서 손실 함수는 일반적으로 모델 매개변수와 입력 데이터를 전달받아 모델을 적용하고 스칼라 목적 함수 값(Scalar Objective Value)을 반환한다. jax.value_and_grad 변환은 손실과 기울기를 계산하며, Optax는 매개변수 갱신(Parameter Update)을 수행한다. 이후 전체 학습 단계(Complete Training Step)는 jax.jit를 사용하여 컴파일할 수 있으며, 여러 장치로 확장할 때는 적절한 병렬 실행 전략을 도입할 수 있다.

성공적인 변환 기반 프로그래밍(Transformation-based Programming)을 위해서는 순수 함수(Pure Function), 명시적 상태 관리(Explicit State Management), 호환되는 제어 흐름(Compatible Control Flow), 예측 가능한 배열 구조(Predictable Array Structure)가 필요하다. 숨겨진 부수 효과(Hidden Side Effect), 지원되지 않는 Python 연산(Unsupported Python Operation), 데이터 의존적 제어 흐름(Data-dependent Control Flow)은 추적 오류(Tracing Error) 또는 컴파일 오류(Compilation Error)를 발생시킬 수 있다. 개발자는 변환을 적용하기 전에 수치적 정확성(Numerical Correctness)을 검증하고, 최적화 이후에는 컴파일 오버헤드(Compilation Overhead), 메모리 소비(Memory Consumption), 실행 성능(Execution Performance)을 평가해야 한다.

궁극적으로 jit, grad, vmap, pmap은 최적화된 실행(Optimized Execution), 자동 미분(Automatic Differentiation), 벡터화된 연산(Vectorized Computation), 장치 수준 병렬성(Device-level Parallelism)을 위한 통합 개념 프레임워크(Unified Conceptual Framework)를 확립한다. 각 변환의 개별 역할(Individual Responsibility)과 상호작용(Interaction)을 이해하면 개발자는 연산 로직을 불필요하게 중복하지 않고 효율적인 JAX/Flax 학습 파이프라인을 구축할 수 있다. 이러한 기반은 이후의 모델 정의(Model Definition), Optax 최적화(Optax Optimization), 학습 상태 관리(Training State Management), 확장 가능한 다중 장치 학습 워크플로우(Scalable Multi-device Learning Workflow)를 지원한다.

## 04.04 Flax Model Definition [w/Code]

![](images/image5.png){width="7.268055555555556in" height="7.268055555555556in"}

Flax는 JAX를 기반으로 구축된 신경망 개발 라이브러리(Neural Network Development Library)로, 모델 정의(Model Definition), 매개변수 구성(Parameter Organization), 연산 상태 관리(Computational State Management)를 위한 구조화된 추상화(Structured Abstraction)를 제공한다. JAX가 수치 연산(Numerical Operations)과 함수 변환(Function Transformation)을 제공하는 반면, Flax는 재사용 가능한 신경망 구성 요소(Reusable Neural Network Component)를 구축하기 위한 상위 수준 프레임워크(Higher-level Framework)를 확립한다. 이러한 조합은 실험적 모델 개발(Experimental Model Development)과 확장 가능한 머신러닝 학습 파이프라인(Scalable Machine Learning Training Pipeline)을 모두 지원한다.

Flax의 모델 정의는 신경망 아키텍처(Neural Network Architecture)를 수치 매개변수 값(Numerical Parameter Value) 및 실행 전략(Execution Strategy)으로부터 분리하는 것을 강조한다. 개발자는 계층(Layer) 사이의 연산 관계(Computational Relationship)를 기술하며, 프레임워크는 매개변수 초기화(Parameter Initialization)와 모델 연산 적용(Model Computation Application)을 위한 메커니즘을 제공한다. 이러한 분리를 통해 모델 아키텍처는 자동 미분(Automatic Differentiation), 컴파일(Compilation), 벡터화(Vectorization), 분산 실행(Distributed Execution)과의 호환성을 유지할 수 있다.

Flax는 일반적으로 Linen과 NNX라고 알려진 두 가지 주요 프로그래밍 인터페이스(Programming Interface)를 제공한다. Linen은 함수형 모델 적용(Functional Model Application)과 명시적 변수 컬렉션(Explicit Variable Collection)을 강조하는 반면, NNX는 통합 상태 관리(Integrated State Management)를 포함하는 객체 지향 접근 방식(Object-oriented Approach)을 도입한다. 두 인터페이스는 모두 JAX를 기반으로 구축되며 JAX의 연산 변환(Computational Transformation)을 지원한다. 이하에서는 함수형 모델 정의(Functional Model Definition)의 기본 원칙을 설명하기 위해 주로 Linen을 사용한다.

Linen 인터페이스에서 신경망 아키텍처는 일반적으로 flax.linen.Module을 상속하는 클래스(Class)를 생성하여 정의한다. 모듈(Module)은 학습 가능한 매개변수(Trainable Parameter), 하위 모듈(Subordinate Module), 구성 가능한 아키텍처 속성(Configurable Architectural Property)을 포함할 수 있는 연산 구성 요소(Computational Component)를 나타낸다. 개별 모듈은 단순한 수학적 변환(Mathematical Transformation), 완전한 신경망 계층(Neural Network Layer), 또는 상호작용하는 여러 구성 요소로 이루어진 전체 모델 아키텍처(Model Architecture)를 표현할 수 있다.

Linen 모듈은 은닉 유닛 수(Number of Hidden Units), 출력 차원(Output Dimension), 합성곱 커널 크기(Convolutional Kernel Size), 활성화 설정(Activation Setting) 등을 클래스 속성(Class Attribute)을 통해 아키텍처 구성(Architectural Configuration)으로 선언할 수 있다. 이러한 속성은 학습된 수치 상태(Learned Numerical State)가 아니라 모델의 구조적 특성(Structural Characteristic)을 정의한다. 명시적인 아키텍처 구성(Explicit Architectural Configuration)은 다양한 실험 조건(Experimental Condition)에서 모델 정의를 더욱 쉽게 재현하고 수정하며 재사용할 수 있도록 한다.

Flax Linen은 하위 모듈을 선언하고 순전파 연산(Forward Computation)을 정의하기 위한 두 가지 주요 접근 방식을 제공한다. setup() 메서드는 개발자가 연산 과정에서 계층을 적용하기 전에 재사용 가능한 계층 정의(Reusable Layer Definition)를 초기화할 수 있도록 한다. 또는 \@nn.compact 데코레이터(Decorator)를 사용하여 연산 메서드(Computational Method) 내부에서 계층과 매개변수를 직접 선언할 수 있다. 두 접근 방식은 모두 명시적 매개변수 관리(Explicit Parameter Management)를 유지하면서 모듈형 아키텍처 구성(Modular Architecture Construction)을 지원한다.

간결한 정의 방식(Compact Definition Style)은 순차적 신경망(Sequential Neural Network)과 비교적 단순한 연산 구조(Computational Structure)에서 특히 편리하다. 모델은 **call**() 메서드를 통해 순전파 연산을 정의하고 필요한 시점에 계층을 인스턴스화(Instantiation)할 수 있다. 예를 들어, 완전 연결 계층(Dense Layer)에 비선형 활성화(Nonlinear Activation)를 적용하고 또 다른 완전 연결 계층을 연결하면 별도의 계층 선언 메서드(Layer Declaration Method) 없이 완전한 다층 퍼셉트론(Multilayer Perceptron, MLP)을 표현할 수 있다.

Flax는 flax.linen 네임스페이스(Namespace)를 통해 사전 정의된 신경망 계층(Predefined Neural Network Layer)의 포괄적인 집합을 제공한다. 일반적인 구성 요소에는 완전 연결 계층(Dense), 합성곱 계층(Conv), 임베딩 계층(Embed), 배치 정규화(BatchNorm), 계층 정규화(LayerNorm), 드롭아웃(Dropout), 어텐션 관련 모듈(Attention-related Module)이 포함된다. 이러한 구성 요소는 JAX 배열(JAX Array)과 함수 변환을 지원하면서 자주 사용되는 신경망 연산(Neural Network Operations)을 구현한다. 개발자는 사전 정의된 계층과 사용자 정의 수학적 연산(Custom Mathematical Operations)을 결합하여 특화된 아키텍처(Specialized Architecture)를 구축할 수 있다.

활성화 함수(Activation Function)는 신경망 계층 사이에 비선형 연산 동작(Nonlinear Computational Behavior)을 도입한다. relu, gelu, sigmoid, softmax와 같은 함수는 Linen 또는 JAX 수치 연산 인터페이스(Numerical Interface)를 사용하여 Flax 모델 정의에 통합할 수 있다. 활성화 함수의 선택은 모델 아키텍처, 학습 목적(Learning Objective), 예상 출력 특성(Expected Output Characteristic)에 따라 달라진다. 적절한 활성화 설계(Activation Design)는 효과적인 기울기 전파(Gradient Propagation)와 표현 학습(Representation Learning)에 기여한다.

매개변수 초기화(Parameter Initialization)는 Flax 모델 생명주기(Model Lifecycle)에서 독립적인 연산 단계이다. 모델 구성 과정에서 모든 수치 매개변수를 자동으로 생성하는 프레임워크와 달리 Linen은 일반적으로 model.init() 메서드를 통해 매개변수를 초기화한다. 이 메서드는 의사 난수 생성기 키(Pseudorandom Number Generator Key, PRNG Key)와 대표 입력 데이터(Representative Input Data)를 전달받아 프레임워크가 매개변수 형태(Parameter Shape)를 결정하고 필요한 변수 컬렉션(Variable Collection)을 구성할 수 있도록 한다.

예를 들어, variables = model.init(key, example_input)은 지정된 난수 키(Random Key)와 대표 입력 배열(Representative Input Array)을 사용하여 모델과 관련된 변수를 초기화한다. 입력 형태(Input Shape)는 완전 연결 변환(Dense Transformation) 및 합성곱(Convolution)과 같은 계층에서 요구되는 차원(Dimension)을 결정한다. 개발자는 초기화 입력(Initialization Input)이 실제 학습 과정에서 예상되는 차원 구조(Dimensional Structure)와 수치 데이터 유형(Numerical Data Type)을 정확하게 표현하도록 해야 한다.

초기화된 변수(Initialized Variable)는 일반적으로 JAX와 호환되는 파이트리(PyTree)를 통해 표현되는 중첩 컬렉션(Nested Collection)으로 구성된다. params 컬렉션은 가중치 행렬(Weight Matrix), 합성곱 커널(Convolutional Kernel), 편향(Bias), 기타 학습된 수치 값을 포함하는 학습 가능한 매개변수(Trainable Parameter)를 저장한다. 추가적인 컬렉션에는 학습 불가능한 연산 상태(Non-trainable Computational State)가 포함될 수 있다. 이러한 구성은 미분(Differentiation), 최적화(Optimization), 직렬화(Serialization) 메커니즘을 통해 모델 변수를 체계적으로 처리할 수 있도록 한다.

초기화 이후에는 model.apply() 메서드를 사용하여 모델 연산(Model Computation)을 수행한다. predictions = model.apply(variables, inputs)와 같은 표현식은 제공된 변수 컬렉션과 입력 데이터를 사용하여 정의된 아키텍처를 적용한다. 초기화(Initialization)와 적용(Application)의 분리는 수치적 의존성(Numerical Dependencies)을 명시적으로 표현하며, 동일한 모델 아키텍처가 구조적 정의(Structural Definition)를 다시 구성하지 않고도 서로 다른 매개변수 값(Parameter Value)을 사용하여 동작할 수 있도록 한다.

사용자 정의 학습 가능 매개변수(Custom Trainable Parameter)는 Linen 모듈 내부에서 self.param() 메서드를 통해 도입할 수 있다. 개발자는 매개변수 이름(Parameter Name), 초기화 함수(Initialization Function), 필요한 초기화 인수(Initialization Argument)를 지정하며, 적절한 경우 매개변수의 형태(Shape)도 포함한다. 이러한 메커니즘은 특화된 수학적 변환(Specialized Mathematical Transformation), 사용자 정의 어텐션 메커니즘(Custom Attention Mechanism), 학습 가능한 스케일링 계수(Learnable Scaling Factor), 사전 정의된 신경망 계층으로 직접 표현되지 않는 기타 구성 요소를 구현하는 데 유용하다.

매개변수 초기화 전략(Parameter Initialization Strategy)은 초기 학습 단계(Early Training Stage)에서 신경망의 수치적 동작(Numerical Behavior)에 영향을 미친다. Flax는 영 초기화(Zero Initialization), 정규 분포(Normal Distribution), 자비에 초기화(Xavier Initialization), 분산 스케일링(Variance Scaling)과 같은 초기화 방법을 지원한다. 개발자는 계층 특성(Layer Characteristic)과 활성화 함수에 따라 적절한 초기화 전략을 선택해야 한다. 적절한 초기화는 불안정한 기울기 동작(Unstable Gradient Behavior)을 감소시키고 수치 최적화(Numerical Optimization)를 위한 초기 조건(Initial Condition)을 개선할 수 있다.

모델 정의에서는 경사 하강법(Gradient Descent)을 통해 직접 최적화되지 않는 연산 상태(Computational State)도 고려해야 한다. 예를 들어, 배치 정규화(Batch Normalization)는 일반적으로 batch_stats 변수 컬렉션에 저장되는 활성화 통계(Activation Statistics)의 누적 추정값(Running Estimate)을 유지한다. 학습 과정에서는 이러한 통계의 갱신(Update)이 필요할 수 있지만, 추론(Inference)에서는 일반적으로 이전에 누적된 값을 사용한다. Flax는 이러한 상태 전이(State Transition)를 관리하기 위한 명시적 메커니즘(Explicit Mechanism)을 제공한다.

model.apply()의 mutable 인수(Argument)는 모델 실행(Model Execution) 중에 변경이 허용되는 변수 컬렉션을 지정한다. 가변 컬렉션(Mutable Collection)이 활성화되면 모델 적용은 연산 출력(Computational Output)과 갱신된 상태(Updated State)를 함께 반환한다. 이러한 함수형 표현(Functional Representation)은 숨겨진 상태 변경(Hidden State Change)을 방지하며, 학습 파이프라인이 학습 가능한 매개변수, 보조 모델 변수(Auxiliary Model Variable), 최적화기 상태(Optimizer State)를 명확하게 구분하여 유지할 수 있도록 한다.

무작위화된 신경망 연산(Randomized Neural Network Operations)은 의사 난수 생성기 키에 대한 명시적 관리(Explicit Management)를 필요로 한다. 예를 들어, 드롭아웃(Dropout)은 과적합(Overfitting)을 감소시키기 위해 학습 과정에서 확률적 활성화 마스킹(Stochastic Activation Masking)을 도입한다. Flax는 이름이 지정된 난수 스트림(Named Random Number Stream)을 통해 난수 키를 제공할 수 있도록 하며, 재현 가능한 실행 동작(Reproducible Execution Behavior)을 유지하면서 매개변수 초기화와 확률적 모델 연산(Stochastic Model Computation)을 개별적으로 제어할 수 있도록 한다.

학습 동작(Training Behavior)과 추론 동작(Inference Behavior)은 모델 정의 내부에서 명시적으로 구분해야 한다. 드롭아웃과 배치 정규화 같은 계층은 실행 모드(Execution Mode)에 따라 서로 다르게 동작한다. 개발자는 일반적으로 이러한 차이를 제어하기 위해 training 또는 deterministic 인수를 도입한다. 명시적 실행 모드(Explicit Execution Mode)는 평가 결과(Evaluation Result)의 일관성을 유지하고 추론 과정에서 학습 전용 확률적 동작(Training-specific Stochastic Behavior)이 의도하지 않게 발생하지 않도록 하는 데 도움이 된다.

복잡한 신경망 아키텍처(Complex Neural Network Architecture)는 여러 Flax 모듈을 계층적 구조(Hierarchical Structure)로 조합하여 구축할 수 있다. 잔차 블록(Residual Block), 합성곱 단계(Convolutional Stage), 어텐션 블록(Attention Block), 예측 헤드(Prediction Head)는 독립적이고 재사용 가능한 구성 요소(Reusable Component)로 구현할 수 있다. 계층적 모델 조합(Hierarchical Model Composition)은 아키텍처의 명확성(Architectural Clarity)을 향상시키고 구성 요소 수준 테스트(Component-level Testing)를 단순화하며, 전체 모델을 다시 설계하지 않고 개별 신경망 구조를 교체할 수 있도록 한다.

입력 및 출력 형태 관리(Input and Output Shape Management)는 Flax 모델 정의에서 중요한 책임이다. 완전 연결 계층은 일반적으로 마지막 특성 차원(Final Feature Dimension)을 변환하는 반면, 합성곱 계층은 구성된 공간 차원(Spatial Dimension)에 걸쳐 연산을 수행한다. 개발자는 형태 변경(Reshaping), 풀링(Pooling), 연결(Concatenation), 잔차 연결(Residual Connection)이 호환되는 배열 구조(Compatible Array Structure)를 유지하도록 해야 한다. 형태 불일치(Shape Inconsistency)는 대규모 학습(Full-scale Training)을 시작하기 전에 대표적인 순전파 연산(Representative Forward Computation)을 통해 식별해야 한다.

Flax 모델 정의는 JAX 함수 변환(Function Transformation)과 통합되도록 설계되어 있다. 모델 적용은 jax.jit를 사용하여 컴파일할 수 있으며, 모델 연산을 포함하는 스칼라 손실 함수(Scalar Loss Function)는 jax.grad 또는 jax.value_and_grad를 사용하여 미분할 수 있다. 자동 벡터화(Automatic Vectorization)와 장치 수준 병렬성(Device-level Parallelism) 역시 모델 아키텍처를 근본적으로 변경하지 않고 적절한 함수 변환과 샤딩 전략(Sharding Strategy)을 통해 도입할 수 있다.

모델을 완전한 학습 파이프라인(Complete Training Pipeline)에 통합하기 전에 개발자는 매개변수 초기화, 변수 컬렉션, 출력 차원(Output Dimension), 수치 안정성(Numerical Stability), 기울기 호환성(Gradient Compatibility)을 검증해야 한다. model.tabulate()와 같은 Linen 유틸리티(Utility)는 모듈 계층 구조(Module Hierarchy), 매개변수 개수(Parameter Count), 연산 구조(Computational Structure)를 검사하는 데 도움이 될 수 있다. 이러한 사전 검증(Preliminary Verification)은 이후의 최적화 및 분산 학습 단계(Distributed Training Stage)에서 디버깅 복잡성(Debugging Complexity)을 감소시킨다.

궁극적으로 효과적인 Flax 모델 정의는 아키텍처 구성(Architectural Configuration), 학습 가능한 매개변수(Trainable Parameter), 보조 상태(Auxiliary State), 연산 실행(Computational Execution) 사이에 명확한 경계(Clear Boundary)를 확립한다. Linen을 통해 설명된 명시적 함수형 접근 방식(Explicit Functional Approach)은 신경망을 Optax 최적화(Optax Optimization), 학습 상태 관리(Training State Management), 체크포인트 관리(Checkpointing), 이미지 분류(Image Classification), 트랜스포머 아키텍처(Transformer Architecture), 확장 가능한 다중 장치 학습 워크플로우(Scalable Multi-device Learning Workflow)와 통합하기 위한 실용적인 기반을 제공한다.

## 04.05 Optax Optimization Workflow [w/Code]

![](images/image6.png){width="7.268055555555556in" height="7.268055555555556in"}

Optax는 JAX 기반 머신러닝 워크플로우(Machine Learning Workflow)를 위해 설계된 기울기 처리(Gradient Processing) 및 최적화 라이브러리(Optimization Library)이다. Optax는 기울기 변환(Gradient Transformation), 최적화기 상태 관리(Optimizer State Management), 학습률 제어(Learning Rate Control), 모델 매개변수 갱신(Model Parameter Update)을 위한 조합 가능한 메커니즘(Composable Mechanism)을 제공한다. JAX/Flax 학습 파이프라인(Training Pipeline)에서 Optax는 함수형 프로그래밍 원칙(Functional Programming Principles)을 유지하면서 자동 미분(Automatic Differentiation)과 반복적 수치 최적화(Iterative Numerical Optimization) 사이의 연결을 확립한다.

모델 매개변수를 내부적으로 수정하는 최적화 프레임워크(Optimization Framework)와 달리 Optax는 명시적인 함수형 접근 방식(Explicit Functional Approach)을 따른다. 최적화 연산(Optimization Operations)은 기울기(Gradient), 최적화기 상태(Optimizer State), 필요한 경우 현재 모델 매개변수(Current Model Parameter)를 입력으로 전달받는다. 이러한 연산은 원래의 값을 직접 수정하는 대신 매개변수 갱신 값(Parameter Update)과 새로운 최적화기 상태를 반환한다. 이러한 설계는 예측 가능한 실행(Predictable Execution), 재현성(Reproducibility), 컴파일(Compilation), 분산 학습(Distributed Training)을 지원한다.

Optax의 기본 추상화(Fundamental Abstraction)는 optax.GradientTransformation으로 표현되는 기울기 변환(Gradient Transformation)이다. 기울기 변환은 수치적 갱신 값(Numerical Update)이 생성되는 방식을 정의하는 초기화 함수(Initialization Function)와 갱신 함수(Update Function)를 제공한다. 초기화 함수는 필요한 최적화기 상태를 구성하며, 갱신 함수는 선택된 최적화 알고리즘(Optimization Algorithm)의 수학적 규칙(Mathematical Rule)에 따라 입력되는 기울기 또는 갱신 값을 처리한다.

최적화 워크플로우(Optimization Workflow)는 일반적으로 Flax 모델이 정의되고 매개변수가 초기화된 이후에 시작된다. 개발자는 학습 목적(Learning Objective), 모델 아키텍처(Model Architecture), 데이터세트 특성(Dataset Characteristic), 연산 제약사항(Computational Constraint)을 기반으로 적절한 최적화기(Optimizer)를 선택한다. 일반적인 선택에는 확률적 경사 하강법(Stochastic Gradient Descent, SGD), 모멘텀 기반 최적화(Momentum-based Optimization), Adam, AdamW, RMSProp이 포함되며, 각각 서로 다른 수렴 특성(Convergence Characteristic)과 적응 특성(Adaptation Characteristic)을 제공한다.

확률적 경사 하강법(Stochastic Gradient Descent)은 계산된 기울기의 반대 방향으로 학습률(Learning Rate)에 의해 조정된 크기만큼 모델 매개변수를 갱신한다. Optax는 선택적 모멘텀(Momentum)과 네스테로프 가속(Nesterov Acceleration)을 지원하는 optax.sgd()를 통해 이러한 알고리즘을 제공한다. 갱신 메커니즘(Update Mechanism)은 비교적 단순하지만, 확률적 경사 하강법은 최적화 동작(Optimization Behavior), 수렴 안정성(Convergence Stability), 일반화 성능(Generalization Performance)을 평가하기 위한 중요한 기준선(Baseline)으로 활용된다.

Adam은 적응형 학습률(Adaptive Learning Rate)과 기울기의 1차 및 2차 모멘트 추정값(First and Second Moment Estimates)을 결합한다. Optax는 optax.adam()을 통해 이러한 알고리즘을 구현하며, 개발자가 학습률, 지수 감쇠 계수(Exponential Decay Coefficient), 수치 안정성 상수(Numerical Stability Constant)를 구성할 수 있도록 한다. Adam은 적응형 갱신 메커니즘(Adaptive Update Mechanism)이 학습 과정에서 모델 매개변수 사이의 기울기 크기(Gradient Magnitude) 차이에 대응할 수 있기 때문에 널리 사용된다.

AdamW는 적응형 기울기 변환(Adaptive Gradient Transformation)으로부터 가중치 감쇠(Weight Decay)를 분리함으로써 Adam 최적화 접근 방식을 확장한다. optax.adamw() 함수는 이러한 메커니즘을 제공하며, 트랜스포머 아키텍처(Transformer Architecture)와 기타 심층 신경망(Deep Neural Network)에서 자주 사용된다. 적응형 최적화 알고리즘(Adaptive Optimization Algorithm)을 사용할 경우 그 효과가 일반적으로 동일하지 않으므로, 개발자는 분리형 가중치 감쇠(Decoupled Weight Decay)와 기존의 L2 정규화(L2 Regularization)를 구분해야 한다.

최적화 알고리즘을 선택한 이후에는 optimizer.init(params) 메서드를 사용하여 내부 상태(Internal State)를 초기화한다. 생성된 최적화기 상태에는 모멘텀 버퍼(Momentum Buffer), 기울기 모멘트 추정값(Gradient Moment Estimate), 단계 카운터(Step Counter), 기타 알고리즘별 수치 정보(Algorithm-specific Numerical Information)가 포함될 수 있다. 이러한 값은 일반적으로 JAX와 호환되는 파이트리(PyTree)로 구성되며, 이를 통해 컴파일된 연산(Compiled Computation)과 명시적 학습 상태 관리(Explicit Training State Management)에 참여할 수 있다.

최적화 과정(Optimization Process)에는 모델 예측값(Model Prediction)과 목표 출력값(Desired Output) 사이의 차이를 측정하는 미분 가능한 손실 함수(Differentiable Loss Function)가 필요하다. Flax 워크플로우에서 손실 함수는 일반적으로 모델 매개변수와 학습 배치(Training Batch)를 전달받아 모델을 적용하고 스칼라 목적 함수 값(Scalar Objective Value)을 계산한다. 분류(Classification), 회귀(Regression), 시퀀스 모델링(Sequence Modeling) 작업은 각각의 학습 목적과 출력 구조(Output Structure)에 따라 서로 다른 손실 함수 구성(Loss Formulation)을 요구한다.

Optax는 학습 목적 함수(Training Objective)의 구성을 단순화할 수 있는 사전 정의된 손실 함수(Predefined Loss Function)도 제공한다. optax.softmax_cross_entropy(), optax.softmax_cross_entropy_with_integer_labels(), optax.sigmoid_binary_cross_entropy()와 같은 함수는 일반적인 분류 작업(Classification Task)을 지원한다. 개발자는 예측값 형식(Prediction Format), 목표값 표현(Target Representation), 축소 연산 전략(Reduction Strategy)이 선택된 손실 함수와 호환되도록 해야 한다.

jax.value_and_grad 변환은 일반적으로 스칼라 손실 값(Scalar Loss Value)과 모델 매개변수에 대한 기울기를 함께 계산하는 데 사용된다. 생성된 기울기는 대응하는 매개변수 파이트리 구조(Parameter PyTree Structure)를 따른다. 이러한 호환성(Compatibility)을 통해 Optax는 수동으로 구현된 도함수 계산(Manual Derivative Calculation)이나 개별 매개변수 순회(Individual Parameter Traversal) 없이 여러 계층(Layer)과 매개변수 그룹(Parameter Group)에 걸쳐 기울기를 체계적으로 처리할 수 있다.

기울기가 계산되면 optimizer.update(grads, opt_state, params) 메서드는 매개변수 갱신 값(Parameter Update)과 새로운 최적화기 상태(New Optimizer State)를 생성한다. 현재 매개변수(Current Parameter)는 분리형 가중치 감쇠를 포함하여 매개변수 값에 의존하는 변환에 필요하다. 특히 생성된 갱신 값은 모델 매개변수를 완전히 대체하는 값(Replacement Value)이 아니라 기존 매개변수에 적용해야 하는 수치적 변화량(Numerical Change)을 나타낸다는 점이 중요하다.

optax.apply_updates(params, updates) 함수는 계산된 갱신 값을 현재 모델 매개변수에 적용하고 갱신된 매개변수 구조(Updated Parameter Structure)를 반환한다. 이러한 연산은 개별 최적화 반복(Individual Optimization Iteration)을 완료한다. 이후 갱신된 매개변수와 최적화기 상태는 다음 학습 단계(Training Step)로 전달되며, 이를 통해 전체 학습 생명주기(Training Lifecycle)에 걸쳐 명시적인 수치 상태 전이(Numerical State Transition)의 연속적인 흐름을 확립한다.

학습률 관리(Learning Rate Management)는 최적화 워크플로우 설계(Optimization Workflow Design)의 핵심 구성 요소이다. Optax는 일정한 학습률(Constant Learning Rate)과 최적화 단계(Optimization Step)에 따라 변경되는 동적 학습률 스케줄(Dynamic Learning Rate Schedule)을 모두 지원한다. 적절한 스케줄링(Scheduling)은 초기화(Initialization), 점진적 최적화(Progressive Optimization), 최종 수렴(Final Convergence)을 포함하는 다양한 학습 단계(Training Phase)에서 매개변수 갱신 크기(Update Magnitude)를 제어함으로써 수렴 동작(Convergence Behavior)을 개선할 수 있다.

일반적인 스케줄링 메커니즘(Scheduling Mechanism)에는 지수 감쇠(Exponential Decay), 코사인 감쇠(Cosine Decay), 선형 스케줄링(Linear Scheduling), 웜업 전략(Warmup Strategy)이 포함된다. Optax는 optax.exponential_decay(), optax.cosine_decay(), optax.warmup_cosine_decay_schedule()과 같은 함수를 제공한다. 개발자는 스케줄링이 학습 에포크(Training Epoch) 또는 처리된 샘플(Processed Sample)에 자동으로 대응한다고 가정하기보다 계획된 최적화기 갱신 횟수(Number of Optimizer Updates)를 기준으로 스케줄 지속 기간(Schedule Duration)을 계산해야 한다.

기울기 클리핑(Gradient Clipping)은 최적화 안정성(Optimization Stability)을 향상시키기 위한 또 다른 중요한 기법이다. optax.clip_by_global_norm() 변환은 기울기 값의 전체 노름(Global Norm)이 지정된 임계값(Threshold)을 초과할 때 이를 제한한다. 이러한 메커니즘은 기울기 폭발(Exploding Gradient)이 발생하기 쉬운 심층 신경망(Deep Neural Network)과 시퀀스 모델(Sequence Model)에서 특히 유용하다. 그러나 지나치게 제한적인 클리핑(Excessively Restrictive Clipping)은 유용한 학습 신호(Learning Signal)를 억제하고 최적화 효과(Optimization Effectiveness)를 감소시킬 수 있다.

Optax의 대표적인 특성 중 하나는 optax.chain()을 사용하여 여러 기울기 변환을 조합(Composition)할 수 있다는 것이다. 개발자는 기울기 클리핑(Gradient Clipping), 적응형 스케일링(Adaptive Scaling), 가중치 감쇠(Weight Decay), 학습률 변환(Learning Rate Transformation)을 하나의 통합 최적화 절차(Unified Optimization Procedure)로 결합할 수 있다. 각 연산은 이전 변환의 출력값(Output Value)을 처리하므로 변환 순서(Transformation Order)는 중요하며, 최종 매개변수 갱신 값에 영향을 미칠 수 있다.

서로 다른 모델 구성 요소(Model Component)는 서로 다른 최적화 전략(Optimization Strategy)을 필요로 할 수 있다. 예를 들어, 사전 학습된 특성 추출 계층(Pretrained Feature Extraction Layer)은 새롭게 초기화된 예측 헤드(Newly Initialized Prediction Head)보다 낮은 학습률을 사용하는 것이 유리할 수 있다. Optax는 마스킹(Masking)과 분할(Partitioning) 메커니즘을 통해 매개변수별 변환(Parameter-specific Transformation)을 지원한다. 이러한 기능은 복잡한 모델 아키텍처 전반에서 선택적 매개변수 동결(Selective Parameter Freezing), 차등 학습률(Differentiated Learning Rate), 맞춤형 정규화(Customized Regularization)를 가능하게 한다.

목표 유효 배치 크기(Effective Batch Size)가 가용 가속기 메모리(Available Accelerator Memory)의 한계를 초과하는 경우 기울기 누적(Gradient Accumulation)을 도입할 수 있다. Optax는 최적화기 갱신을 수행하기 전에 여러 학습 반복(Training Iteration)에 걸쳐 기울기를 누적하기 위한 optax.MultiSteps와 같은 메커니즘을 제공한다. 개발자는 처리된 샘플과 매개변수 갱신 사이의 의도된 관계를 유지하기 위해 누적 간격(Accumulation Interval), 손실 정규화(Loss Normalization), 학습률 스케줄(Learning Rate Schedule)을 조정해야 한다.

전체 최적화 단계(Complete Optimization Step)는 Python 실행 오버헤드(Python Execution Overhead)를 감소시키고 가속기 활용률(Accelerator Utilization)을 향상시키기 위해 jax.jit를 사용하여 컴파일할 수 있다. 컴파일된 학습 함수(Compiled Training Function)는 일반적으로 모델 적용(Model Application), 손실 계산(Loss Calculation), 기울기 계산(Gradient Computation), 최적화기 상태 갱신(Optimizer State Update), 매개변수 갱신(Parameter Update)을 통합한다. 안정적인 배열 형태(Stable Array Shape)와 일관된 파이트리 구조(Consistent PyTree Structure)는 반복적인 학습 과정에서 불필요한 재컴파일(Recompilation)을 최소화하는 데 도움이 된다.

수치 안정성(Numerical Stability)은 전체 최적화 과정에 걸쳐 모니터링(Monitoring)해야 한다. 비유한 손실 값(Non-finite Loss), 폭발적인 기울기 노름(Exploding Gradient Norm), 과도하게 큰 매개변수 갱신 값(Excessively Large Parameter Update), 불안정한 학습 곡선(Unstable Learning Curve)은 부적절한 최적화 설정(Optimization Setting)을 나타낼 수 있다. Optax는 전체 노름을 측정하고 특정 비유한 갱신 조건(Non-finite Update Condition)을 처리하기 위한 유틸리티(Utility)를 제공하지만, 이러한 메커니즘은 수치적 문제(Numerical Problem)에 대한 체계적인 조사를 대체하기보다 보완해야 한다.

다중 장치 학습(Multi-device Training)에서는 복제된 모델 매개변수(Replicated Model Parameter)에 일관된 갱신을 적용하기 전에 기울기를 적절하게 집계(Aggregation)해야 한다. Optax는 학습 함수(Training Function)가 제공하는 기울기 구조(Gradient Structure)를 처리하며, JAX는 필요한 집단 통신(Collective Communication)과 샤딩 메커니즘(Sharding Mechanism)을 제공한다. 기울기 집계(Gradient Aggregation), 손실 정규화(Loss Normalization), 최적화기 상태 배치(Optimizer State Placement)를 조정하는 것은 올바른 분산 최적화 동작(Distributed Optimization Behavior)을 유지하는 데 필수적이다.

궁극적으로 효과적인 Optax 최적화 워크플로우(Optax Optimization Workflow)는 손실 함수 정의(Loss Definition), 자동 미분(Automatic Differentiation), 기울기 변환(Gradient Transformation), 학습률 스케줄링(Learning Rate Scheduling), 명시적 매개변수 갱신(Explicit Parameter Update)을 재현 가능한 연산 과정(Reproducible Computational Process)으로 통합한다. 모델 매개변수와 학습 진행 상태(Training Progress)뿐만 아니라 최적화기 상태를 함께 보존하는 것은 신뢰할 수 있는 체크포인트 관리(Checkpointing), 중단된 학습 복구(Interrupted Training Recovery), 통제된 실험(Controlled Experimentation), 확장 가능한 JAX/Flax 학습 파이프라인(Scalable JAX/Flax Training Pipeline)을 위한 기반을 확립한다.

## 04.06 Training State and Checkpointing [w/Code]

![](images/image7.png){width="7.268055555555556in" height="7.268055555555556in"}

학습 상태 관리(Training State Management)와 체크포인트 관리(Checkpointing)는 신뢰할 수 있는 JAX/Flax 학습 파이프라인(Training Pipeline)의 필수 구성 요소이다. 모델 정의(Model Definition)가 신경망 아키텍처(Neural Network Architecture)를 확립하고 Optax가 최적화 메커니즘(Optimization Mechanism)을 제공하는 반면, 학습 상태 관리는 학습 반복(Training Iteration) 사이의 연속성을 유지하는 데 필요한 수치 정보(Numerical Information)를 구성한다. 체크포인트 관리는 이러한 정보를 보존하여 연산 진행 상태(Computational Progress)를 복구하고 평가하며 재현할 수 있도록 한다.

가변 모델 객체(Mutable Model Object)에 광범위하게 의존하는 프레임워크와 달리 JAX 기반 워크플로우는 함수형 연산(Functional Computation)을 통한 명시적 상태 전이(Explicit State Transition)를 강조한다. 각 학습 반복은 현재 연산 상태(Current Computational State)를 전달받아 수치 연산(Numerical Operations)을 수행하고 갱신된 상태(Updated State)를 반환한다. 이러한 접근 방식은 모델 매개변수(Model Parameter)와 최적화기 정보(Optimizer Information)의 변화 과정을 투명하게 표현하면서 컴파일(Compilation), 자동 미분(Automatic Differentiation), 분산 실행(Distributed Execution)을 지원한다.

신경망의 학습 상태(Training State)는 일반적으로 모델 매개변수, 최적화기 상태(Optimizer State), 최적화 단계 카운터(Optimization Step Counter)를 포함한다. 아키텍처와 학습 요구사항(Training Requirements)에 따라 배치 정규화 통계(Batch Normalization Statistics), 난수 생성기 키(Random Number Generator Key), 학습률 스케줄링 정보(Learning Rate Scheduling Information), 기울기 누적 버퍼(Gradient Accumulation Buffer)와 같은 추가적인 정보가 포함될 수 있다. 이러한 요소들은 학습을 올바르게 지속하는 데 필요한 수치적 조건(Numerical Condition)을 종합적으로 기술한다.

Flax Linen은 flax.training.train_state 모듈을 통해 TrainState라고 불리는 편리한 추상화(Abstraction)를 제공한다. 이러한 추상화는 일반적으로 필요한 학습 구성 요소(Training Component)를 JAX 변환(JAX Transformation)과 호환되는 구조화된 객체(Structured Object)로 구성한다. 표준 필드(Standard Field)에는 현재 단계(Current Step), 모델 적용 함수(Model Application Function), 학습 가능한 매개변수(Trainable Parameter), 최적화기 변환(Optimizer Transformation), 최적화기 상태가 포함되며, 함수형 학습 루프(Functional Training Loop)를 구현하기 위한 일관된 기반을 제공한다.

학습 상태는 TrainState.create() 메서드를 사용하여 초기화할 수 있다. 개발자는 모델 적용 함수, 초기화된 모델 매개변수(Initialized Model Parameter), Optax 최적화기 변환(Optax Optimizer Transformation)을 제공한다. 이 메서드는 대응하는 최적화기 상태를 초기화하고 초기 학습 단계(Initial Training Step)를 설정한다. 이러한 절차는 Flax 모델 정의(Flax Model Definition)와 Optax 최적화(Optax Optimization)를 통합 연산 상태 표현(Unified Computational State Representation) 내부에서 연결한다.

TrainState 추상화는 불변 상태 관리 원칙(Immutable State Management Principles)을 따른다. 학습 연산(Training Operations)은 기존 필드(Existing Field)를 직접 수정하는 대신 최신 수치 값(Latest Numerical Value)을 포함하는 갱신된 상태 객체(Updated State Object)를 생성한다. 이러한 동작은 JAX 함수형 프로그래밍(Functional Programming)과 일치하며 연산 의존성(Computational Dependencies)에 대한 이해를 단순화한다. 또한 숨겨진 가변 변수(Hidden Mutable Variable)에 의존하지 않고 상태 전이가 컴파일된 학습 함수(Compiled Training Function)에 참여할 수 있도록 한다.

TrainState의 apply_gradients() 메서드는 계산된 기울기(Calculated Gradient)를 적용하기 위한 편리한 인터페이스(Interface)를 제공한다. 내부적으로 이 메서드는 구성된 Optax 변환(Configured Optax Transformation)을 호출하고 생성된 매개변수 갱신 값(Parameter Update)을 적용하며 학습 단계 카운터(Training Step Counter)를 증가시킨다. 반환된 상태(Returned State)는 갱신된 모델 매개변수와 최적화기 정보를 포함하므로 최적화 워크플로우(Optimization Workflow)의 명시적 함수형 구조(Explicit Functional Structure)를 유지하면서 반복적인 구현 작업(Repetitive Implementation Detail)을 줄인다.

일반적인 학습 단계(Training Step)는 현재 TrainState 객체와 입력 배치(Input Batch)를 전달받는다. 모델 적용 함수는 예측값(Prediction)을 생성하고, 손실 함수(Loss Function)는 목적 함수(Objective Function)를 평가하며, jax.value_and_grad는 손실과 매개변수 기울기(Parameter Gradient)를 계산한다. 이후 기울기는 apply_gradients()에 전달되어 다음 학습 상태(Next Training State)를 생성한다. 이러한 연산 순서(Computational Sequence)는 효율적인 반복 실행(Repeated Execution)을 위해 jax.jit를 사용하여 컴파일할 수 있다.

표준 TrainState 구현(Standard TrainState Implementation)은 복잡한 신경망 아키텍처(Complex Neural Network Architecture)에서 요구하는 모든 변수를 포함하지 않을 수 있다. 개발자는 배치 정규화 통계(Batch Normalization Statistics), 난수 키(Random Key), 지수 이동 평균(Exponential Moving Average, EMA), 기타 수치 상태(Numerical State)를 위한 추가 필드(Additional Field)를 정의하여 이러한 추상화를 확장할 수 있다. 이러한 확장(Extension)은 변환 및 직렬화 메커니즘(Serialization Mechanism)이 일관되게 처리할 수 있도록 JAX 파이트리 규칙(JAX PyTree Convention)과의 호환성을 유지해야 한다.

배치 정규화(Batch Normalization)는 보조 모델 상태(Auxiliary Model State)를 보존하는 것의 중요성을 보여준다. 학습 과정에서 정규화 계층(Normalization Layer)은 학습 가능한 매개변수와 구별되는 활성화 통계(Activation Statistics)의 누적 추정값(Running Estimate)을 갱신한다. 이러한 갱신된 통계(Updated Statistics)는 이후의 학습 반복으로 전달되어야 하며 체크포인트 관리 과정에서도 보존되어야 한다. 이러한 정보를 누락하면 모델 가중치(Model Weight)가 올바르게 복원되더라도 일관되지 않은 추론 동작(Inconsistent Inference Behavior)이 발생할 수 있다.

난수 생성기 상태(Random Number Generator State) 역시 JAX 학습 파이프라인 내부에서 명시적으로 관리해야 한다. 드롭아웃(Dropout), 데이터 증강(Data Augmentation), 확률적 샘플링(Stochastic Sampling)에 사용되는 난수 키는 체계적으로 파생되어야 하며, 재현 가능한 학습 지속(Reproducible Training Continuation)이 요구되는 경우 보존되어야 한다. 관련 난수 상태(Random State)를 복원하지 않고 모델 매개변수만 복원하면 학습 재개(Training Resumption) 이후 서로 다른 확률적 연산 순서(Sequence of Stochastic Operations)가 생성될 수 있다.

체크포인트 관리(Checkpointing)는 충분한 연산 정보(Computational Information)를 영구 저장소(Persistent Storage)에 주기적으로 저장하는 과정을 의미한다. 체크포인트(Checkpoint)는 최적화의 특정 단계에서 학습 상태를 표현하며 실행이 중단될 경우 복구 지점(Recovery Point)을 제공한다. 신뢰할 수 있는 체크포인트 관리는 장시간 실행되는 실험(Long-running Experiment), 하드웨어 장애(Hardware Failure), 소프트웨어 오류(Software Error), 인프라 유지보수(Infrastructure Maintenance) 과정에서 상당한 연산 진행 상태가 손실될 위험을 감소시킨다.

완전한 학습 체크포인트(Complete Training Checkpoint)는 학습된 모델 매개변수(Learned Model Parameter) 이상의 정보를 보존해야 한다. 최적화기 모멘트 추정값(Optimizer Moment Estimate), 모멘텀 버퍼(Momentum Buffer), 최적화 카운터(Optimization Counter), 보조 모델 변수(Auxiliary Model Variable), 관련 난수 상태는 모두 이후의 학습 동작(Training Behavior)에 영향을 미칠 수 있다. 모델 가중치만 저장하는 것은 추론(Inference)이나 전이 학습(Transfer Learning)에 충분한 경우가 많지만, 일반적으로 기존 최적화 과정(Original Optimization Process)과 동일한 학습 지속을 보장하지는 않는다.

Orbax는 JAX 및 Flax 생태계(Ecosystem)에서 일반적으로 사용되는 체크포인트 관리 라이브러리(Checkpointing Library)이다. Orbax의 체크포인트 인터페이스(Checkpointing Interface)는 구조화된 파이트리 데이터(Structured PyTree Data), 분산 배열(Distributed Array), 확장 가능한 저장 연산(Scalable Storage Operations)을 지원한다. Orbax를 학습 파이프라인에 통합함으로써 개발자는 명시적 상태 관리(Explicit State Management) 및 가속기 기반 연산(Accelerator-based Computation)과의 호환성을 유지하는 체계적인 체크포인트 생성(Checkpoint Creation) 및 복원 절차(Restoration Procedure)를 확립할 수 있다.

체크포인트 생성은 학습 루프(Training Loop) 내부에서 명확하게 정의된 경계(Clearly Defined Boundary)에서 수행되어야 한다. 완료된 최적화 단계(Completed Optimization Step) 이후에 저장하면 모델 매개변수, 최적화기 상태, 진행 카운터(Progress Counter)가 동일한 연산 단계(Computational Stage)에 대응하도록 보장할 수 있다. 일관되지 않은 체크포인트 생성 시점(Inconsistent Checkpoint Timing)은 서로 불일치하는 상태 구성 요소(Mismatched State Component)를 생성하여 복원의 신뢰성을 저하시키거나 이후 최적화 동작에 예상치 못한 변화를 발생시킬 수 있다.

체크포인트 생성 빈도(Checkpoint Frequency)는 복구 요구사항(Recovery Requirements), 저장 공간 소비(Storage Consumption), 연산 오버헤드(Computational Overhead) 사이의 균형을 유지해야 한다. 빈번한 체크포인트 생성은 실행 중단 시 손실되는 학습 진행량을 감소시키지만 저장 활동(Storage Activity)을 증가시킨다. 반대로 낮은 체크포인트 생성 빈도는 오버헤드를 감소시키지만 잠재적인 복구 비용(Recovery Cost)을 증가시킨다. 적절한 생성 간격(Checkpoint Interval)은 학습 기간(Training Duration), 모델 크기(Model Size), 저장 대역폭(Storage Bandwidth), 인프라 신뢰성(Infrastructure Reliability), 가용 연산 자원(Available Computational Resources)에 따라 결정된다.

체크포인트 보존 정책(Checkpoint Retention Policy)은 저장된 학습 상태 중 어떤 상태를 장기적으로 유지할 것인지 결정한다. 실용적인 정책은 최근 체크포인트(Recent Checkpoint), 주기적으로 선택된 주요 이정표(Milestone), 우수한 검증 성능(Validation Performance)과 관련된 체크포인트를 보존할 수 있다. 모든 체크포인트를 유지하면 상당한 저장 용량(Storage Capacity)이 소비될 수 있으며, 특히 최적화기 상태의 크기가 추론에 필요한 모델 매개변수 표현(Model Parameter Representation)보다 상당히 큰 경우 이러한 문제가 더욱 두드러진다.

비동기 체크포인트 관리(Asynchronous Checkpointing)는 대규모 학습 상태를 저장하는 과정에서 발생하는 실행 중단(Execution Interruption)을 감소시킬 수 있다. 지원되는 Orbax 구성(Orbax Configuration)은 이후의 연산이 지속되는 동안 특정 저장 연산(Storage Operations)이 진행될 수 있도록 한다. 그러나 비동기 저장(Asynchronous Saving)은 이에 의존하는 복원 작업, 체크포인트 삭제(Checkpoint Deletion), 애플리케이션 종료(Application Termination)가 발생하기 전에 체크포인트 연산이 성공적으로 완료되도록 신중하게 조정해야 한다. 저장 오류(Storage Error) 역시 명시적으로 처리해야 한다.

체크포인트 복원(Checkpoint Restoration)은 이전에 저장된 정보로부터 수치적 학습 상태(Numerical Training State)를 재구성한다. 복원된 상태(Restored State)는 현재 애플리케이션에서 예상하는 모델 아키텍처, 매개변수 형태(Parameter Shape), 수치 데이터 유형(Numerical Data Type), 최적화기 구성(Optimizer Configuration)과의 호환성을 유지해야 한다. 개발자는 복원된 수치 값(Restored Numerical Value)을 통합하기 전에 모델 적용 함수와 최적화기 변환처럼 직렬화되지 않는 필수 구성 요소(Non-serialized Component)를 재구성해야 한다.

학습 재개(Training Resumption)는 복원된 최적화 단계(Restored Optimization Step)와 나머지 학습 워크플로우(Remaining Training Workflow) 사이의 조정을 필요로 한다. 학습률 스케줄(Learning Rate Schedule), 검증 간격(Validation Interval), 로깅 카운터(Logging Counter), 데이터세트 반복 위치(Dataset Iteration Position)는 복원된 진행 상태를 반영해야 한다. 정확한 학습 지속(Exact Training Continuation)을 위해서는 데이터 셔플링 상태(Data Shuffling State)를 복원하고 비결정적 연산(Nondeterministic Operations)을 제어하는 작업이 추가로 필요할 수 있다. 체크포인트가 성공적으로 로드되었다는 사실만으로 이후의 학습 결과가 동일하다는 것이 보장되지는 않는다.

분산 체크포인트 관리(Distributed Checkpointing)는 모델 매개변수와 최적화기 상태가 여러 가속기(Accelerator)에 걸쳐 분할(Partitioning)되는 경우 추가적인 고려 사항을 도입한다. 체크포인트 메커니즘(Checkpointing Mechanism)은 논리적 배열 구조(Logical Array Structure)를 보존하고 의도한 장치 배치(Device Placement) 또는 샤딩 구성(Sharding Configuration)으로 적절하게 복원할 수 있도록 지원해야 한다. Orbax는 분산 JAX 배열(Distributed JAX Array)을 처리하기 위한 기능을 제공하지만, 서로 다른 하드웨어 구성(Hardware Configuration) 사이의 복원에는 호환되는 메타데이터(Metadata)와 명시적 검증(Explicit Validation)이 필요하다.

저장된 상태를 운영 환경 복구(Production Recovery)에 활용하기 전에 체크포인트 무결성(Checkpoint Integrity)을 검증해야 한다. 개발자는 테스트 복원(Test Restoration)을 수행하고 매개변수 구조(Parameter Structure)를 비교하며 최적화 카운터를 검사하고 대표적인 순전파 연산(Representative Forward Computation)을 실행할 수 있다. 체크포인트 메타데이터(Checkpoint Metadata)에는 서로 다른 연산 환경(Computing Environment)에서 신뢰할 수 있는 재구성(Reliable Reconstruction)을 지원하기 위해 모델 구성(Model Configuration), 소프트웨어 의존성(Software Dependencies), 학습 설정(Training Setting), 관련 데이터세트 버전(Dataset Version)도 문서화해야 한다.

궁극적으로 학습 상태 관리(Training State Management)와 체크포인트 관리(Checkpointing)는 JAX/Flax 최적화를 복구 가능하고 재현 가능한 연산 워크플로우(Recoverable and Reproducible Computational Workflow)로 전환한다. 명시적 상태 전이(Explicit State Transition), 포괄적인 체크포인트 내용(Comprehensive Checkpoint Contents), 통제된 보존 정책(Controlled Retention Policy), 검증된 복원 절차(Validated Restoration Procedure)는 체계적인 실험(Systematic Experimentation)을 지원하면서 학습 진행 상태를 보호한다. 이러한 기반은 신뢰할 수 있는 이미지 분류(Image Classification), 트랜스포머 학습(Transformer Training), 분산 최적화(Distributed Optimization), 이후의 모델 평가(Model Evaluation) 및 배포(Deployment)를 가능하게 한다.

## 04.07 Image Classification with Flax [w/Code]

![](images/image8.png){width="7.268055555555556in" height="7.268055555555556in"}

Flax를 활용한 이미지 분류(Image Classification with Flax)는 JAX 기반 신경망 개발(JAX-based Neural Network Development)의 기본 원칙을 실질적으로 적용하는 사례를 제공한다. 완전한 분류 워크플로우(Classification Workflow)는 이미지 전처리(Image Preprocessing), 모델 정의(Model Definition), 매개변수 초기화(Parameter Initialization), 자동 미분(Automatic Differentiation), 최적화(Optimization), 성능 평가(Performance Evaluation)를 통합한다. 이러한 구성 요소는 재현성(Reproducibility), 연산 효율성(Computational Efficiency), 확장성(Scalability)을 지원하는 명시적 함수형 학습 파이프라인(Explicit Functional Training Pipeline) 내부에서 동작한다.

이미지 분류(Image Classification)의 목적은 입력 이미지(Input Image)를 하나 이상의 사전 정의된 의미적 범주(Predefined Semantic Category)에 할당하는 것이다. 일반적인 단일 레이블 분류 작업(Single-label Classification Task)에서 각 이미지는 하나의 목표 클래스(Target Class)와 연결되며, 신경망은 사용 가능한 모든 클래스에 대한 예측 점수(Prediction Score)를 생성한다. 학습은 대표적인 이미지 샘플(Representative Image Sample) 전반에서 예측 클래스 점수(Predicted Class Score)와 정답 레이블(Ground-truth Label) 사이의 일치도를 향상시키기 위해 모델 매개변수(Model Parameter)를 조정한다.

이미지 분류 개발(Image Classification Development)은 적절한 데이터세트(Dataset)를 준비하는 과정에서 시작된다. MNIST, Fashion-MNIST, CIFAR-10, CIFAR-100과 같은 공개 데이터세트(Public Dataset)는 분류 워크플로우를 검증하기 위한 표준화된 환경(Standardized Environment)을 제공한다. 산업용 애플리케이션(Industrial Application)에서는 제품 범주(Product Category), 표면 상태(Surface Condition), 제조 결함(Manufacturing Defect), 운영 환경(Operational Environment)을 표현하는 사용자 정의 데이터세트(Custom Dataset)가 필요할 수 있다. 데이터세트 품질(Dataset Quality)은 학습된 시각적 표현(Learned Visual Representation)의 신뢰성에 직접적인 영향을 미친다.

데이터세트는 의도된 평가 프로토콜(Evaluation Protocol)에 따라 학습 데이터세트(Training Dataset), 검증 데이터세트(Validation Dataset), 테스트 데이터세트(Test Dataset)로 분할해야 한다. 학습 데이터(Training Data)는 모델 매개변수를 최적화하는 데 사용되며, 검증 데이터(Validation Data)는 구성 선택(Configuration Selection)을 지원하고, 테스트 데이터(Test Data)는 일반화 성능(Generalization Performance)에 대한 독립적인 평가(Independent Assessment)를 제공한다. 특히 여러 이미지가 동일한 물리적 객체(Physical Object) 또는 데이터 획득 시퀀스(Acquisition Sequence)에서 생성된 경우 데이터 누출(Data Leakage)을 방지하기 위해 신중한 데이터 분할(Data Partitioning)이 필요하다.

Flax는 하나의 필수적인 데이터 로딩 프레임워크(Data Loading Framework)를 강제하지 않는다. 개발자는 NumPy, TensorFlow 데이터세트(TensorFlow Datasets), Grain 또는 기타 호환되는 데이터 처리 라이브러리(Data Processing Library)를 사용하여 입력 파이프라인(Input Pipeline)을 구축할 수 있다. 주요 요구사항은 이미지 배치(Image Batch)와 목표 레이블(Target Label)이 JAX 연산에 적합한 배열 구조(Array Structure)로 변환되어야 한다는 것이다. 효율적인 입력 파이프라인은 불필요한 메모리 전송(Memory Transfer)을 최소화하고 일관된 배치 차원(Consistent Batch Dimension)을 유지해야 한다.

이미지 전처리(Image Preprocessing)는 일반적으로 크기 조정(Resizing), 수치 데이터 유형 변환(Numerical Type Conversion), 픽셀 스케일링(Pixel Scaling), 정규화(Normalization)를 포함한다. Flax Linen으로 구현된 합성곱 모델(Convolutional Model)은 일반적으로 배치 크기(Batch Size), 높이(Height), 너비(Width), 채널(Channel) 순서로 표현되는 채널 후행 이미지 표현(Channel-last Image Representation)을 사용한다. 일관된 이미지 차원(Image Dimension)과 수치 데이터 유형(Numerical Data Type)을 유지하면 JAX 컴파일(Compilation)과의 호환성이 향상되고 반복적인 학습 과정에서 불필요한 재컴파일(Recompilation)을 감소시킬 수 있다.

데이터 증강(Data Augmentation)은 이미지 외관(Image Appearance)에 통제된 변형(Controlled Variation)을 도입하여 학습 샘플(Training Sample)의 다양성을 향상시킨다. 무작위 자르기(Random Cropping), 수평 반전(Horizontal Flipping), 회전(Rotation), 밝기 조정(Brightness Adjustment), 색상 변환(Color Transformation)이 자주 사용된다. 데이터 증강 전략(Augmentation Strategy)은 클래스 레이블의 의미적 정보(Semantic Meaning)를 보존하고 현실적인 운영 조건(Realistic Operating Condition)을 반영해야 한다. 무작위 변환(Randomized Transformation)은 재현성을 지원하기 위해 체계적인 시드 관리(Seed Management) 또는 난수 키 관리(Random Key Management)도 필요로 한다.

기본적인 Flax 이미지 분류기(Image Classifier)는 flax.linen.Module을 통해 정의된 합성곱 신경망(Convolutional Neural Network, CNN)을 사용하여 구현할 수 있다. 합성곱 계층(Convolutional Layer)은 공간적 특성(Spatial Feature)을 추출하고, 활성화 함수(Activation Function)는 비선형 동작(Nonlinear Behavior)을 도입하며, 풀링 연산(Pooling Operations)은 공간 차원(Spatial Dimension)을 감소시킨다. 이후의 완전 연결 계층(Dense Layer) 또는 전역 풀링(Global Pooling)과 분류 헤드(Classification Head)는 추출된 표현(Extracted Representation)을 사용 가능한 클래스에 대응하는 예측 점수로 변환한다.

\@nn.compact 데코레이터(Decorator)는 순차적 합성곱 아키텍처(Sequential Convolutional Architecture)를 정의하기 위한 편리한 메커니즘(Mechanism)을 제공한다. 개발자는 nn.Conv를 사용하여 합성곱 계층을 선언하고, nn.relu와 같은 비선형 변환(Nonlinear Transformation)을 적용하며, 풀링 함수(Pooling Function)를 통해 공간 차원 축소(Spatial Reduction)를 도입할 수 있다. 최종 분류 계층(Final Classification Layer)은 일반적으로 목표 클래스 수(Number of Target Classes)와 동일한 출력 차원(Output Dimension)을 가진 nn.Dense를 사용하여 로짓(Logit)이라고 알려진 정규화되지 않은 예측 점수(Unnormalized Prediction Score)를 생성한다.

더욱 발전된 이미지 분류 아키텍처(Advanced Image Classification Architecture)는 잔차 연결(Residual Connection), 정규화 계층(Normalization Layer), 깊이별 합성곱(Depthwise Convolution), 어텐션 메커니즘(Attention Mechanism)을 포함할 수 있다. Flax는 재사용 가능한 신경망 모듈(Reusable Neural Network Module)을 통해 이러한 구성 요소의 모듈형 구성(Modular Construction)을 지원한다. 아키텍처 복잡성(Architectural Complexity)은 더 큰 신경망이 항상 우수한 실질적 성능을 제공한다고 가정하기보다 데이터세트 크기(Dataset Size), 분류 난이도(Classification Difficulty), 연산 자원(Computational Resources), 배포 요구사항(Deployment Requirements)에 따라 선택해야 한다.

모델 아키텍처를 정의한 이후에는 model.init() 메서드를 사용하여 매개변수를 초기화한다. 필요한 매개변수 형태(Parameter Shape)를 확립하기 위해 대표 이미지 배치(Representative Image Batch)와 의사 난수 생성기 키(Pseudorandom Number Generator Key, PRNG Key)를 제공한다. 생성된 변수 컬렉션(Variable Collection)은 학습 가능한 매개변수(Trainable Parameter)와 필요한 경우 보조 상태(Auxiliary State)를 포함한다. 사전 순전파 연산(Preliminary Forward Computation)을 통해 모델이 예상된 출력 차원(Expected Output Dimension)을 생성하는지 확인해야 한다.

model.apply() 메서드는 초기화되거나 갱신된 모델 변수(Model Variable)와 입력 이미지 배치를 사용하여 순전파 연산(Forward Computation)을 수행한다. 단일 레이블 분류(Single-label Classification)의 경우 출력은 일반적으로 배치 크기와 클래스 수(Number of Classes)에 대응하는 차원을 가진다. 이러한 로짓은 상대적인 클래스 점수(Relative Class Score)를 나타내며, 별도의 소프트맥스 변환(Softmax Transformation)을 사전에 적용하지 않고도 적절한 분류 손실 함수(Classification Loss Function)에 직접 전달할 수 있다.

교차 엔트로피 손실(Cross-entropy Loss)은 지도 학습 기반 이미지 분류(Supervised Image Classification)에서 일반적으로 사용된다. Optax는 각 이미지가 정수형 클래스 식별자(Integer Class Identifier)와 연결되는 작업을 위해 optax.softmax_cross_entropy_with_integer_labels()를 제공한다. 이 함수는 로짓과 목표 레이블을 기반으로 개별 샘플 손실(Individual Sample Loss)을 계산한다. 배치 전체에 걸쳐 이러한 손실을 평균화하면 자동 미분과 기울기 기반 최적화(Gradient-based Optimization)에 적합한 스칼라 목적 함수 값(Scalar Objective Value)이 생성된다.

jax.value_and_grad 변환은 분류 손실(Classification Loss)과 모델 매개변수에 대한 기울기(Gradient)를 함께 계산한다. 이후 Optax는 Adam, AdamW, 확률적 경사 하강법(Stochastic Gradient Descent, SGD)과 같은 선택된 최적화 알고리즘(Optimization Algorithm)을 사용하여 이러한 기울기를 처리한다. 최적화기 구성(Optimizer Configuration)은 아키텍처, 데이터세트 특성(Dataset Characteristic), 학습률 요구사항(Learning Rate Requirements), 예상 학습 기간(Expected Training Duration)을 반영해야 한다.

Flax TrainState는 모델 매개변수, 최적화기 상태(Optimizer State), 모델 적용 함수(Model Application Function), 학습 진행 상태(Training Progress)를 구성하기 위한 구조화된 메커니즘(Structured Mechanism)을 제공한다. 각 학습 단계(Training Step)는 현재 상태(Current State)와 이미지 배치를 전달받아 예측값과 기울기를 계산하고 갱신된 상태(Updated State)를 반환한다. 더욱 복잡한 분류 아키텍처에서 요구되는 배치 정규화 통계(Batch Normalization Statistics)와 난수 키(Random Key)를 보존하기 위해 추가 필드(Additional Field)를 도입할 수 있다.

전체 학습 단계(Complete Training Step)는 연산 효율성을 향상시키고 반복적인 Python 실행 오버헤드(Python Execution Overhead)를 감소시키기 위해 jax.jit를 사용하여 컴파일할 수 있다. 안정적인 이미지 해상도(Stable Image Resolution), 일관된 배치 차원, 예측 가능한 매개변수 구조(Predictable Parameter Structure)는 컴파일 효율성(Compilation Efficiency)을 유지하는 데 도움이 된다. 최초 실행(First Execution)에는 상당한 컴파일 지연 시간(Compilation Latency)이 포함될 수 있으므로 성능 측정(Performance Measurement)에서는 초기화 오버헤드(Initialization Overhead)와 정상 상태 학습 처리량(Steady-state Training Throughput)을 구분해야 한다.

분류 정확도(Classification Accuracy)는 예측 성능(Predictive Performance)을 측정하기 위한 직관적인 지표를 제공한다. 예측 클래스 식별자(Predicted Class Identifier)는 일반적으로 클래스 차원(Class Dimension)을 따라 로짓에 jax.numpy.argmax()를 적용하여 얻는다. 이러한 식별자를 정답 레이블과 비교하면 올바르게 분류된 샘플의 비율(Proportion of Correctly Classified Samples)을 결정할 수 있다. 클래스 빈도(Class Frequency) 또는 오분류 결과(Misclassification Consequence)가 상당히 다른 경우 정확도(Accuracy)는 추가적인 평가 지표(Evaluation Metric)와 함께 해석해야 한다.

검증(Validation)은 매개변수 최적화(Parameter Optimization)에서 제외된 데이터를 사용하여 주기적으로 수행해야 한다. 평가 함수(Evaluation Function)는 학습 가능한 매개변수나 최적화기 상태를 갱신하지 않고 모델을 적용한다. 드롭아웃(Dropout)과 배치 정규화 갱신(Batch Normalization Update)을 포함하는 학습 전용 동작(Training-specific Behavior)은 적절하게 비활성화해야 한다. 일관된 평가 절차(Consistent Evaluation Procedure)를 통해 개발자는 동등한 실험 조건(Equivalent Experimental Condition)에서 아키텍처, 최적화 구성(Optimization Configuration), 체크포인트(Checkpoint)를 비교할 수 있다.

애플리케이션 요구사항(Application Requirements)이 더욱 상세한 분석을 요구하는 경우 이미지 분류 평가(Image Classification Evaluation)는 전체 정확도(Aggregate Accuracy)를 넘어 확장되어야 한다. 혼동 행렬(Confusion Matrix), 클래스별 정밀도(Class-specific Precision), 재현율(Recall), F1 점수(F1 Score)는 전체 정확도가 감출 수 있는 체계적인 취약점(Systematic Weakness)을 드러낼 수 있다. 잘못 분류된 이미지(Misclassified Image)를 검사하는 과정은 레이블링 불일치(Labeling Inconsistency), 불충분한 시각적 다양성(Insufficient Visual Diversity), 모호한 범주(Ambiguous Category), 학습된 특성 표현(Learned Feature Representation)의 한계를 식별하는 데에도 도움이 된다.

학습률 스케줄링(Learning Rate Scheduling), 가중치 감쇠(Weight Decay), 데이터 증강(Data Augmentation), 조기 종료(Early Stopping)는 적절하게 구성되었을 때 일반화 성능을 향상시킬 수 있다. 이러한 기법은 무분별하게 적용하기보다 통제된 실험(Controlled Experiment)을 통해 선택해야 한다. 학습 및 검증 손실 곡선(Training and Validation Loss Curve)을 모니터링하면 과소적합(Underfitting), 과적합(Overfitting), 최적화 불안정성(Optimization Instability)을 구분할 수 있으며, 모델 용량(Model Capacity)과 학습 하이퍼파라미터(Training Hyperparameter)를 체계적으로 조정하는 데 도움이 된다.

체크포인트 관리(Checkpointing)는 선택된 학습 단계(Selected Training Stage)에서 이미지 분류 실험(Image Classification Experiment)의 연산 상태(Computational State)를 보존한다. 학습 지속(Training Continuation)이 필요한 경우 모델 매개변수, 최적화기 정보(Optimizer Information), 보조 변수(Auxiliary Variable), 관련 진행 카운터(Progress Counter)를 저장해야 한다. Orbax는 JAX 및 Flax 구조와 호환되는 체크포인트 관리 기능(Checkpointing Capability)을 제공한다. 검증 기반 체크포인트 선택(Validation-based Checkpoint Selection)은 단순히 낮은 학습 손실(Training Loss)을 나타내는 모델보다 우수한 일반화 성능을 입증하는 모델을 보존할 수 있도록 한다.

분류 작업 부하(Classification Workload)가 단일 가속기(Single Accelerator)의 범위를 넘어 확장되면 JAX는 여러 장치에 걸친 데이터 병렬 실행(Data-parallel Execution)과 명시적 배열 샤딩(Explicit Array Sharding)을 지원한다. 이미지 배치는 적절한 기울기 집계(Gradient Aggregation)와 평가 지표 축소 연산(Metric Reduction)을 통해 참여 가속기(Participating Accelerator) 사이에 분할될 수 있다. 분산 실행(Distributed Execution)은 처리량(Throughput)을 향상시키고 가용 연산 자원(Available Computational Resources)을 효율적으로 활용하면서 기존 학습 목적 함수(Original Training Objective)의 수학적 의미(Mathematical Meaning)를 보존해야 한다.

궁극적으로 Flax를 활용한 이미지 분류는 JAX 함수 변환(JAX Function Transformation), 모듈형 신경망 정의(Modular Neural Network Definition), Optax 최적화(Optax Optimization), 명시적 학습 상태(Explicit Training State), 체크포인트 관리(Checkpointing)가 완전한 학습 워크플로우(Complete Learning Workflow) 내부에서 어떻게 함께 동작하는지를 보여준다. 이러한 구현은 전이 학습(Transfer Learning), 잔차 신경망(Residual Network), 비전 트랜스포머(Vision Transformer), 산업 검사(Industrial Inspection), 확장 가능한 다중 장치 학습(Scalable Multi-device Training)을 포함하는 고급 컴퓨터 비전 애플리케이션(Advanced Computer Vision Application)을 위한 재사용 가능한 기반(Reusable Foundation)을 제공한다.

## 04.08 Transformer Workflow with JAX [w/Code]

![](images/image9.png){width="7.268055555555556in" height="7.268055555555556in"}

JAX를 활용한 트랜스포머 워크플로우(Transformer Workflow with JAX)는 함수형 수치 연산(Functional Numerical Computation), 모듈형 신경망 구성(Modular Neural Network Construction), 자동 미분(Automatic Differentiation), 가속기 지향 실행(Accelerator-oriented Execution)을 결합한다. Flax는 트랜스포머 모델(Transformer Model)을 구현하는 데 필요한 아키텍처 구성 요소(Architectural Component)를 제공하며, Optax는 모델의 최적화(Optimization)를 지원한다. 이러한 라이브러리는 자연어 처리(Natural Language Processing), 컴퓨터 비전(Computer Vision), 시퀀스 모델링(Sequence Modeling), 멀티모달 학습(Multimodal Learning)을 위한 유연한 학습 환경(Flexible Training Environment)을 확립한다.

트랜스포머 아키텍처(Transformer Architecture)는 입력 요소(Input Element) 사이의 관계를 모델링하기 위해 순환 연산(Recurrent Operation)이나 기존의 합성곱 연산(Convolutional Operation)보다 주로 어텐션 메커니즘(Attention Mechanism)에 의존한다. 자기 어텐션(Self-attention)은 개별 토큰(Token)이 시퀀스(Sequence) 내부의 다른 토큰과 상호작용하도록 하여 모델이 문맥적 의존성(Contextual Dependency)을 포착할 수 있도록 한다. 이러한 연산 구조(Computational Structure)는 현대적인 하드웨어 가속기(Hardware Accelerator)에서의 병렬 실행(Parallel Execution)에 특히 적합하다.

완전한 트랜스포머 워크플로우(Complete Transformer Workflow)는 학습 목적(Learning Objective)을 정의하고 적절한 데이터세트(Dataset)를 준비하는 과정에서 시작된다. 언어 모델링(Language Modeling), 텍스트 분류(Text Classification), 기계 번역(Machine Translation), 시퀀스 생성(Sequence Generation)은 서로 다른 입력 표현(Input Representation)과 목표 구조(Target Structure)를 요구한다. 개발자는 모델 아키텍처를 구현하기 전에 일관된 데이터 형식(Data Format), 시퀀스 길이(Sequence Length), 어휘 구성(Vocabulary Configuration), 평가 절차(Evaluation Procedure)를 확립해야 한다.

토큰화(Tokenization)는 텍스트 입력(Textual Input)을 JAX 배열(JAX Array)에서 처리할 수 있는 수치형 토큰 식별자(Numerical Token Identifier)로 변환한다. 애플리케이션에 따라 토큰화에는 하위 단어 분할(Subword Segmentation), 바이트 쌍 인코딩(Byte-pair Encoding, BPE), WordPiece 또는 SentencePiece가 사용될 수 있다. 생성된 토큰 시퀀스(Token Sequence)는 배치(Batch)로 구성되며, 필요한 경우 패딩(Padding)과 절단(Truncation)이 적용된다. 일관된 시퀀스 차원(Consistent Sequence Dimension)은 효율적인 컴파일(Compilation)과 예측 가능한 메모리 소비(Memory Consumption)를 유지하는 데 도움이 된다.

임베딩 계층(Embedding Layer)은 이산적인 토큰 식별자(Discrete Token Identifier)를 연속적인 벡터 표현(Continuous Vector Representation)으로 변환한다. Flax Linen은 어휘 요소(Vocabulary Element)를 수치적 특성 벡터(Numerical Feature Vector)와 연결하는 학습 가능한 임베딩 테이블(Trainable Embedding Table)을 구성하기 위해 nn.Embed를 제공한다. 표준 자기 어텐션(Standard Self-attention)은 본질적으로 시퀀스 순서(Sequence Order)를 인코딩하지 않으므로 위치 정보(Positional Information)도 도입해야 한다. 일반적인 접근 방식에는 학습형 위치 임베딩(Learned Positional Embedding), 사인파 인코딩(Sinusoidal Encoding), 회전 위치 임베딩(Rotary Positional Embedding, RoPE)이 포함된다.

어텐션 메커니즘(Attention Mechanism)은 쿼리(Query), 키(Key), 값(Value) 투영(Projection)을 통해 입력 표현 사이의 관계를 계산한다. 이러한 투영은 입력 임베딩(Input Embedding)을 어텐션 연산(Attention Computation)에 적합한 수치 공간(Numerical Space)으로 변환한다. 스케일링된 내적 어텐션(Scaled Dot-product Attention)은 쿼리와 키 사이의 유사도(Query-key Similarity)를 평가하고 생성된 점수를 정규화(Normalization)하며, 관련성(Relevance)에 따라 값 표현(Value Representation)을 결합한다. JAX는 배열 변환(Array Transformation)을 통해 이러한 연산을 효율적으로 표현한다.

다중 헤드 어텐션(Multi-head Attention)은 여러 표현 부분 공간(Representation Subspace)을 동시에 처리함으로써 어텐션 메커니즘을 확장한다. 각 어텐션 헤드(Attention Head)는 서로 다른 문맥적 관계(Contextual Relationship)를 학습할 수 있으며, 이를 통해 모델은 입력 시퀀스(Input Sequence) 내부의 다양한 패턴(Diverse Pattern)을 포착할 수 있다. Flax는 nn.MultiHeadDotProductAttention과 같은 어텐션 모듈(Attention Module)을 제공하여 재사용 가능한 트랜스포머 아키텍처(Reusable Transformer Architecture) 내부에서 구성 가능한 어텐션 계층(Configurable Attention Layer)의 구현을 단순화한다.

어텐션 마스크(Attention Mask)는 어텐션 연산 과정에서 어떤 시퀀스 요소(Sequence Element)가 서로 상호작용할 수 있는지를 제어한다. 패딩 마스크(Padding Mask)는 인위적인 패딩 토큰(Artificial Padding Token)이 의미 있는 표현(Meaningful Representation)에 영향을 미치는 것을 방지하며, 인과적 마스크(Causal Mask)는 자기회귀 모델(Autoregressive Model)이 미래 토큰(Future Token)에 접근하는 것을 방지한다. 올바른 마스크 구성(Mask Construction), 브로드캐스팅(Broadcasting), 마스크 결합(Mask Combination)은 유효한 학습 목적을 유지하고 의도하지 않은 정보 누출(Information Leakage)을 방지하는 데 필수적이다.

트랜스포머 블록(Transformer Block)은 일반적으로 다중 헤드 어텐션(Multi-head Attention), 순방향 신경망(Feedforward Neural Network), 잔차 연결(Residual Connection), 정규화 연산(Normalization Operation)을 결합한다. 순방향 신경망은 개별 토큰 표현(Individual Token Representation)에 독립적으로 비선형 변환(Nonlinear Transformation)을 적용하며, 잔차 연결은 연속적인 계층(Successive Layer)에 걸쳐 정보를 보존한다. 계층 정규화(Layer Normalization)는 수치 안정성(Numerical Stability)에 기여하며, 정규화 계층의 배치 위치(Placement)는 심층 트랜스포머 아키텍처(Deep Transformer Architecture)의 최적화 동작(Optimization Behavior)에 영향을 미친다.

Flax는 flax.linen.Module과 재사용 가능한 하위 모듈(Reusable Submodule)을 통해 모듈형 트랜스포머 구성(Modular Transformer Construction)을 지원한다. 개발자는 임베딩 구성 요소(Embedding Component), 어텐션 블록(Attention Block), 순방향 계층(Feedforward Layer), 정규화 연산, 출력 헤드(Output Head)를 독립적인 아키텍처 단위(Architectural Unit)로 정의할 수 있다. 은닉 차원(Hidden Dimension), 어텐션 헤드 수(Attention Head Count), 중간 특성 크기(Intermediate Feature Size), 계층 깊이(Layer Depth)와 같은 구성 가능한 매개변수(Configurable Parameter)는 다양한 모델 구성(Model Configuration)에 걸친 체계적인 실험(Systematic Experimentation)을 가능하게 한다.

트랜스포머 아키텍처는 인코더 전용(Encoder-only), 디코더 전용(Decoder-only), 인코더-디코더(Encoder-decoder) 구조로 구성될 수 있다. 인코더 전용 모델(Encoder-only Model)은 일반적으로 표현 학습(Representation Learning)과 분류(Classification)를 지원하며, 디코더 전용 모델(Decoder-only Model)은 자기회귀 언어 생성(Autoregressive Language Generation)에 널리 사용된다. 인코더-디코더 아키텍처는 입력 시퀀스 인코딩(Input Sequence Encoding)과 조건부 출력 생성(Conditional Output Generation)을 결합하므로 번역(Translation) 및 기타 시퀀스 간 변환 작업(Sequence-to-sequence Task)에 적합하다.

모델 초기화(Model Initialization)는 대표 입력 배열(Representative Input Array)과 적절한 의사 난수 생성기 키(Pseudorandom Number Generator Key, PRNG Key)를 사용하여 Flax의 model.init() 메서드를 통해 수행된다. 초기화 과정(Initialization Process)은 임베딩, 어텐션 투영(Attention Projection), 순방향 계층, 출력 구성 요소(Output Component)에 필요한 매개변수 형태(Parameter Shape)를 확립한다. 사전 순전파 연산(Preliminary Forward Computation)을 통해 텐서 차원(Tensor Dimension), 어텐션 마스크 호환성(Attention Mask Compatibility), 수치 데이터 유형(Numerical Data Type), 예상 예측 구조(Expected Prediction Structure)를 검증해야 한다.

트랜스포머 학습(Transformer Training)은 드롭아웃(Dropout)과 같은 확률적 연산(Stochastic Operation)의 명시적 관리(Explicit Management)를 필요로 한다. 서로 다른 학습 단계(Training Step)와 확률적 구성 요소(Stochastic Component)가 적절한 난수 입력(Random Input)을 전달받을 수 있도록 JAX 난수 키(Random Key)를 체계적으로 분할(Splitting)하거나 파생(Derivation)해야 한다. Flax는 결정적 실행 설정(Deterministic Execution Setting)과 제공된 난수 스트림(Random Number Stream)을 통해 드롭아웃 동작을 제어할 수 있도록 하며, 학습 모드(Training Mode)와 추론 모드(Inference Mode) 사이의 일관된 구분을 지원한다.

학습 목적 함수(Training Objective)는 의도된 트랜스포머 애플리케이션(Transformer Application)에 따라 달라진다. 자기회귀 언어 모델링(Autoregressive Language Modeling)은 일반적으로 이전의 문맥 정보(Contextual Information)를 기반으로 후속 토큰(Subsequent Token)을 예측하며, 분류 모델(Classification Model)은 사전 정의된 범주(Predefined Category)와 관련된 점수를 생성한다. 시퀀스 간 변환 모델(Sequence-to-sequence Model)은 인코딩된 입력(Encoded Input)을 조건으로 목표 시퀀스(Target Sequence)를 예측한다. 각각의 목적 함수는 올바르게 정렬된 모델 출력(Model Output), 목표 레이블(Target Label), 손실 계산 절차(Loss Computation Procedure)를 요구한다.

교차 엔트로피 손실(Cross-entropy Loss)은 트랜스포머 기반 분류(Transformer-based Classification)와 언어 모델링(Language Modeling)에서 자주 사용된다. Optax는 로짓(Logit)과 목표 토큰 식별자(Target Token Identifier)에 직접 적용되는 수치적으로 안정적인 손실 함수(Numerically Stable Loss Function)를 제공한다. 패딩된 시퀀스(Padded Sequence)가 학습 배치(Training Batch)에 포함되는 경우 손실 마스킹(Loss Masking)을 통해 패딩 위치(Padding Position)를 목적 함수에서 제외해야 한다. 생성된 손실 값은 유효한 예측 목표(Valid Prediction Target)의 수에 따라 정규화되어야 한다.

자동 미분(Automatic Differentiation)은 스칼라 학습 목적 함수(Scalar Training Objective)와 대응하는 매개변수 기울기(Parameter Gradient)를 계산하는 jax.value_and_grad를 사용하여 수행된다. 생성된 기울기 파이트리(Gradient PyTree)는 트랜스포머 매개변수(Transformer Parameter)의 구조를 따른다. 이러한 명시적 표현(Explicit Representation)을 통해 Optax는 임베딩, 어텐션 계층, 순방향 구성 요소 전반에 걸쳐 적응형 최적화(Adaptive Optimization), 기울기 클리핑(Gradient Clipping), 가중치 감쇠(Weight Decay), 기타 수치 변환(Numerical Transformation)을 일관되게 적용할 수 있다.

AdamW는 적응형 기울기 처리(Adaptive Gradient Processing)와 분리형 가중치 감쇠(Decoupled Weight Decay)를 결합하기 때문에 트랜스포머 학습에서 일반적으로 선택되는 최적화기(Optimizer)이다. 학습 안정성(Training Stability)을 향상시키기 위해 학습률 웜업(Learning Rate Warmup) 이후 코사인 감쇠(Cosine Decay) 또는 선형 감쇠(Linear Decay)를 적용하는 방식이 자주 사용된다. 최적화 설정(Optimization Setting)은 보편적으로 적용 가능한 단일 구성에 의존하기보다 모델 규모(Model Scale), 유효 배치 크기(Effective Batch Size), 학습 기간(Training Duration), 수치 정밀도(Numerical Precision)를 고려해야 한다.

Flax TrainState는 모델 매개변수(Model Parameter), 최적화기 상태(Optimizer State), 모델 적용 함수(Model Application Function), 학습 단계 카운터(Training Step Counter)를 통합된 함수형 표현(Unified Functional Representation)으로 구성한다. 트랜스포머 워크플로우는 난수 키, 기울기 누적 정보(Gradient Accumulation Information), 기타 보조 변수(Auxiliary Variable)를 보존하기 위해 이러한 구조를 확장할 수 있다. 각 학습 반복(Training Iteration)은 갱신된 상태(Updated State)를 반환하므로 연산 의존성(Computational Dependency)을 명시적으로 표현하고 재현 가능한 실행(Reproducible Execution)과 체크포인트 복원(Checkpoint Restoration)을 지원한다.

전체 트랜스포머 학습 단계(Complete Transformer Training Step)는 Python 실행 오버헤드(Python Execution Overhead)를 감소시키고 가속기 지향 최적화(Accelerator-oriented Optimization)를 가능하게 하기 위해 jax.jit를 사용하여 컴파일할 수 있다. 안정적인 텐서 형태(Stable Tensor Shape)와 일관된 매개변수 구조(Consistent Parameter Structure)는 효율적인 컴파일에 기여한다. 시퀀스 길이 변화(Sequence Length Variation)는 추가적인 컴파일을 유발할 수 있으므로 고정 길이 배치 구성(Fixed-length Batching) 또는 시퀀스 버킷팅(Sequence Bucketing)을 통해 연산 효율성(Computational Efficiency)과 불필요한 패딩(Unnecessary Padding) 사이의 균형을 유지할 수 있다.

혼합 정밀도 연산(Mixed-precision Computation)은 대규모 트랜스포머 모델(Large-scale Transformer Model)을 학습할 때 특히 중요하다. JAX와 Flax는 bfloat16 및 float16과 같은 수치 형식(Numerical Format)을 지원하며, 이러한 형식은 호환되는 하드웨어(Compatible Hardware)에서 메모리 소비(Memory Consumption)를 감소시키고 가속기 처리량(Accelerator Throughput)을 향상시킬 수 있다. 수치적으로 민감한 연산(Sensitive Operation), 매개변수 저장(Parameter Storage), 최적화기 상태, 손실 축소 연산(Loss Reduction)은 수치 안정성과 신뢰할 수 있는 수렴(Reliable Convergence)을 유지하기 위해 더 높은 정밀도(Higher Precision)를 필요로 할 수 있다.

트랜스포머 메모리 요구사항(Transformer Memory Requirements)은 모델 크기(Model Size), 배치 크기(Batch Size), 시퀀스 길이가 증가함에 따라 상당히 증가한다. 기존의 전체 자기 어텐션(Full Self-attention)은 시퀀스 길이에 대해 이차적으로 증가하는 연산 비용(Quadratic Computational Cost)과 어텐션 행렬 저장 비용(Attention-matrix Storage Cost)을 발생시킨다. 기울기 누적(Gradient Accumulation), 메모리 효율적 어텐션 구현(Memory-efficient Attention Implementation), jax.checkpoint 또는 Flax의 remat 메커니즘을 활용한 활성화 값 재계산(Activation Rematerialization)은 이러한 제약사항(Constraint)을 관리하는 데 도움이 된다.

검증 절차(Validation Procedure)는 학습 목적과 의도된 애플리케이션을 반영해야 한다. 언어 모델링은 일반적으로 교차 엔트로피 손실(Cross-entropy Loss)과 퍼플렉서티(Perplexity)를 사용하며, 분류 작업(Classification Task)은 정확도(Accuracy), 정밀도(Precision), 재현율(Recall), F1 점수(F1 Score)를 사용할 수 있다. 시퀀스 생성(Sequence Generation)은 추가적인 작업별 평가(Task-specific Evaluation)를 필요로 한다. 검증 과정에서는 학습 전용 확률적 동작(Training-specific Stochastic Behavior)을 비활성화하고 일관된 마스킹(Masking) 및 정규화 절차(Normalization Procedure)를 사용해야 한다.

체크포인트 관리(Checkpointing)는 신뢰할 수 있는 학습 지속(Reliable Training Continuation)에 필요한 트랜스포머 매개변수, 최적화기 상태, 학습 카운터(Training Counter), 기타 정보를 보존한다. Orbax는 분산 배열(Distributed Array)을 포함하여 JAX 기반 환경(JAX-based Environment) 내부에서 구조화된 체크포인트 관리(Structured Checkpoint Management)를 지원한다. 복원된 모델(Restored Model)이 기존 학습 조건(Original Training Condition)과의 호환성을 유지하도록 모델 아키텍처 설정(Model Architecture Setting), 토크나이저 구성(Tokenizer Configuration), 어휘 정의(Vocabulary Definition), 데이터세트 버전(Dataset Version)도 함께 기록해야 한다.

트랜스포머 추론(Transformer Inference)은 학습과는 다른 연산 요구사항(Computational Requirements)을 도입한다. 자기회귀 생성(Autoregressive Generation)은 후속 토큰을 반복적으로 예측하며, 키-값 캐시(Key-value Cache, KV Cache)를 통해 이전에 계산된 어텐션 키(Attention Key)와 값(Attention Value)을 재사용할 수 있다. Flax 어텐션 모듈은 디코딩 지향 메커니즘(Decoding-oriented Mechanism)을 지원하며, JAX 컴파일은 반복적인 생성 효율성(Repeated Generation Efficiency)을 향상시킬 수 있다. 캐시 차원(Cache Dimension), 위치 인덱스(Positional Index), 디코딩 마스크(Decoding Mask)는 신중하게 조정해야 한다.

대규모 트랜스포머 워크플로우(Large-scale Transformer Workflow)는 여러 가속기(Multiple Accelerator)에 걸쳐 모델 연산(Model Computation)과 학습 데이터(Training Data)를 분산함으로써 이점을 얻을 수 있다. JAX는 데이터 병렬화(Data Parallelism), 텐서 병렬화(Tensor Parallelism), 다양한 분산 전략(Distributed Strategy)의 조합을 지원하는 장치 메시(Device Mesh), 배열 샤딩(Array Sharding), 집단 통신 메커니즘(Collective Communication Mechanism)을 제공한다. 효과적인 분할(Effective Partitioning)은 연산 작업 부하(Computational Workload), 메모리 용량(Memory Capacity), 통신 오버헤드(Communication Overhead), 수치적 일관성(Numerical Consistency) 사이의 균형을 유지해야 한다.

궁극적으로 JAX를 활용한 트랜스포머 워크플로우는 모듈형 Flax 아키텍처(Modular Flax Architecture), 함수형 연산(Functional Computation), 자동 미분(Automatic Differentiation), Optax 최적화(Optax Optimization), 명시적 학습 상태 관리(Explicit Training State Management), 확장 가능한 체크포인트 관리(Scalable Checkpointing)를 통합한다. 이러한 조합은 연산 효율성(Computational Efficiency), 실험 재현성(Experimental Reproducibility), 분산 학습 동작(Distributed Training Behavior)에 대한 제어를 유지하면서 고급 시퀀스 모델(Advanced Sequence Model)과 기반 모델(Foundation Model)을 개발하기 위한 재사용 가능한 기반(Reusable Foundation)을 제공한다.

## 04.09 Multi Device Training [w/Code]

![](images/image10.png){width="7.268055555555556in" height="7.268055555555556in"}

JAX의 다중 장치 학습(Multi-device Training)은 통합된 함수형 프로그래밍 환경(Unified Functional Programming Environment) 내부에서 신경망 작업 부하(Neural Network Workload)가 여러 연산 가속기(Computational Accelerator)를 활용할 수 있도록 한다. 학습 데이터(Training Data), 모델 매개변수(Model Parameter), 수치 연산(Numerical Operation)을 여러 장치에 분산함으로써 개발자는 연산 처리량(Computational Throughput)을 증가시키고 더욱 큰 모델을 수용할 수 있다. Flax와 Optax는 모듈형 모델 구성(Modular Model Construction)과 명시적 최적화 상태 관리(Explicit Optimization State Management)를 통해 이러한 기능을 보완한다.

다중 장치 학습의 주요 목적은 개별 가속기(Individual Accelerator)의 연산 및 메모리 한계(Computational and Memory Limitation)를 극복하는 것이다. 대규모 데이터세트(Large-scale Dataset), 복잡한 신경망 아키텍처(Complex Neural Network Architecture), 광범위한 최적화 작업 부하(Optimization Workload)는 단일 장치(Single Device)에서 사용할 수 있는 자원 이상의 연산 자원을 요구할 수 있다. 분산 실행(Distributed Execution)은 학습 과정(Learning Process)의 수학적 기반(Mathematical Foundation)을 보존하면서 조정된 연산(Coordinated Computation)을 통해 이러한 요구사항을 충족할 수 있도록 한다.

JAX는 CPU, GPU, TPU에 걸친 실행을 지원하는 장치 추상화(Device Abstraction)를 제공한다. 개발자는 jax.devices(), jax.local_devices(), jax.device_count(), jax.local_device_count()를 사용하여 가용 연산 자원(Available Computational Resources)을 확인할 수 있다. 전역적으로 사용 가능한 장치(Globally Available Device)와 개별 프로세스(Individual Process)에서 접근할 수 있는 장치 사이의 차이를 이해하는 것은 단일 호스트(Single-host) 및 다중 호스트(Multi-host) 학습 환경을 구성할 때 필수적이다.

데이터 병렬화(Data Parallelism)는 다중 장치 학습에서 가장 널리 사용되는 전략 중 하나이다. 이러한 접근 방식에서는 각 참여 장치(Participating Device)가 모델 매개변수의 복제본(Replica)을 유지하고 학습 배치(Training Batch)의 서로 다른 부분을 처리한다. 개별 데이터 분할(Individual Data Partition)에서 계산된 기울기(Gradient)는 일관된 매개변수 갱신(Consistent Parameter Update)을 생성하기 위해 집계(Aggregation)되며, 이를 통해 여러 가속기가 동일한 최적화 목적 함수(Optimization Objective)에 기여할 수 있다.

전역 배치 크기(Global Batch Size)는 한 번의 최적화 반복(Optimization Iteration) 동안 참여 장치 전체에서 처리되는 학습 샘플(Training Sample)의 총수를 나타낸다. 데이터가 균등하게 분산되는 경우 전역 배치 크기는 장치별 배치 크기(Per-device Batch Size)에 장치 수(Number of Devices)를 곱한 값과 같다. 기울기 누적(Gradient Accumulation)은 유효 배치 크기(Effective Batch Size)를 추가로 증가시킬 수 있으며, 이를 위해 손실 정규화(Loss Normalization), 최적화 설정(Optimization Setting), 학습률 스케줄(Learning Rate Schedule)을 신중하게 조정해야 한다.

JAX는 여러 장치에 걸친 병렬 연산(Parallel Computation)을 표현하기 위한 확립된 메커니즘으로 jax.pmap을 제공한다. 이러한 변환(Transformation)은 지정된 배열 축(Designated Array Axis)을 따라 함수를 매핑(Mapping)하고 참여 장치에서 대응하는 연산을 실행한다. 전통적인 데이터 병렬 워크플로우(Data-parallel Workflow)에서 개발자는 장치 차원(Device Dimension)을 도입하기 위해 입력 배치(Input Batch)의 형태를 변경하고, 가용 가속기 전체에 걸쳐 모델 매개변수와 최적화기 상태(Optimizer State)를 복제한다.

집단 통신 연산(Collective Communication Operation)은 참여 장치가 수치 정보(Numerical Information)를 교환하고 집계할 수 있도록 한다. 매핑된 연산(Mapped Computation) 내부에서 jax.lax.pmean은 이름이 지정된 장치 축(Named Device Axis)에 걸쳐 평균을 계산할 수 있으며, jax.lax.psum은 합산(Summation)을 수행한다. 이러한 연산은 기울기 동기화(Gradient Synchronization)와 분산 평가 지표 계산(Distributed Metric Calculation)에 특히 중요하며, 지역 연산(Local Computation)이 전역 학습 목적 함수(Global Training Objective)에 올바르게 기여하도록 보장한다.

기울기 집계(Gradient Aggregation)는 학습 손실(Training Loss)의 수학적 정의(Mathematical Definition)를 반영해야 한다. 참여 장치가 동일한 가중치를 가진 배치를 처리하는 경우 지역 기울기(Local Gradient)를 평균화하면 예상되는 전역 평균 기울기(Global Mean Gradient)가 생성된다. 패딩(Padding) 또는 불균등한 분할(Uneven Partitioning)로 인해 유효 샘플 수(Valid Sample Count)가 서로 다른 경우에는 가중 집계(Weighted Aggregation)가 필요하다. 잘못된 정규화(Incorrect Normalization)는 최적화 동작(Optimization Behavior)을 변화시키고 단일 장치 실험(Single-device Experiment)과 다중 장치 실험(Multi-device Experiment) 사이의 비교 결과를 왜곡할 수 있다.

현대적인 JAX 워크플로우는 장치 메시(Device Mesh)와 분할 명세(Partition Specification)를 통한 명시적 배열 샤딩(Explicit Array Sharding)도 지원한다. 장치 메시는 연산 장치(Computational Device)를 이름이 지정된 논리적 축(Named Logical Axis)으로 구성하며, 분할 명세는 배열 차원(Array Dimension)이 이러한 축에 걸쳐 어떻게 분산되는지를 기술한다. jax.sharding.NamedSharding 추상화(Abstraction)는 이러한 개념을 연결하여 개발자가 데이터 배치(Data Placement)와 분산 연산(Distributed Computation)을 체계적으로 제어할 수 있도록 한다.

샤딩(Sharding)은 개별 배열(Individual Array)을 여러 장치에 걸쳐 분할할 수 있다는 점에서 단순 매개변수 복제(Simple Parameter Replication)와 다르다. 이러한 기능은 모델 매개변수, 최적화기 상태 또는 중간 활성화 값(Intermediate Activation)이 단일 가속기의 메모리 용량(Memory Capacity)을 초과하는 경우 특히 중요해진다. 적절한 샤딩 전략(Sharding Strategy)은 메모리 요구사항(Memory Requirements)을 분산하는 동시에 성능 최적화(Performance Optimization) 과정에서 고려해야 하는 통신 의존성(Communication Dependency)을 도입한다.

모델 병렬화(Model Parallelism)는 신경망 구성 요소(Neural Network Component) 또는 그 기반이 되는 수치 표현(Numerical Representation)을 참여 장치에 걸쳐 분산한다. 텐서 병렬화(Tensor Parallelism)는 개별 텐서 연산(Individual Tensor Operation)을 분할하며, 파이프라인 병렬화(Pipeline Parallelism)는 연속적인 모델 단계(Successive Model Stage)를 분산한다. 이러한 전략은 데이터 병렬화와 결합하여 가용 하드웨어 자원(Available Hardware Resources) 내에서 대규모 트랜스포머 아키텍처(Large-scale Transformer Architecture)와 기타 높은 연산 요구사항을 가진 신경망을 수용할 수 있다.

jax.jit 변환은 샤딩된 입력 및 출력 배열(Sharded Input and Output Array)을 통해 분산 실행을 지원하며, 컴파일러(Compiler)가 분할된 연산(Partitioned Computation)을 조정할 수 있도록 한다. 개발자는 명시적인 장치별 연산(Explicit Per-device Computation)과 집단 통신(Collective Communication)이 필요한 경우 jax.shard_map을 사용할 수도 있다. 적절한 실행 메커니즘(Execution Mechanism)의 선택은 모델 아키텍처, 통신 요구사항(Communication Requirements), 분산 연산에 대해 요구되는 제어 수준(Level of Control)에 따라 달라진다.

Flax 학습 상태 관리(Flax Training State Management)는 다중 장치 환경(Multi-device Environment)에서도 기본적인 요소로 유지된다. 모델 매개변수, 최적화기 상태, 학습 카운터(Training Counter), 보조 변수(Auxiliary Variable)는 선택된 병렬화 전략(Parallelization Strategy)에 따라 일관되게 복제되거나 분할되어야 한다. TrainState 추상화는 수치 필드(Numerical Field)가 호환되는 배열 구조(Compatible Array Structure)와 장치 배치 명세(Device Placement Specification)를 따르는 경우 분산 JAX 연산(Distributed JAX Computation)에 참여할 수 있다.

Optax 최적화 메커니즘(Optax Optimization Mechanism)은 분산 학습 함수(Distributed Training Function)가 제공하는 기울기 및 매개변수 구조(Gradient and Parameter Structure)에 대해 동작한다. 복제 기반 데이터 병렬 학습(Replicated Data-parallel Training)에서는 여러 장치에 걸쳐 동등한 매개변수 갱신(Equivalent Parameter Update)을 유지하기 위해 동기화된 기울기(Synchronized Gradient)를 사용해야 한다. 샤딩 기반 학습(Sharded Training)에서는 불필요한 복제(Unnecessary Replication)와 과도한 가속기 메모리 소비(Excessive Accelerator Memory Consumption)를 방지하기 위해 최적화기 상태에 적절한 분할 전략(Partitioning Strategy)을 적용해야 한다.

난수 생성(Random Number Generation)은 다중 장치 학습 과정에서 특별한 주의를 필요로 한다. 여러 장치에서 동일한 난수 키(Identical Random Key)를 사용하면 의도하지 않게 상관관계가 있는 드롭아웃 패턴(Correlated Dropout Pattern)이나 데이터 증강 연산(Augmentation Operation)이 생성될 수 있다. JAX는 통제된 실험 재현성(Controlled Experimental Reproducibility)을 유지하면서 장치 식별자(Device Identifier), 프로세스 인덱스(Process Index), 학습 단계(Training Step)로부터 서로 다른 난수 스트림(Distinct Random Stream)을 파생하기 위해 키 분할(Key Splitting)과 jax.random.fold_in()을 제공한다.

분산 입력 파이프라인(Distributed Input Pipeline)은 불필요한 데이터 중복(Data Duplication)이나 통신 오버헤드(Communication Overhead)를 발생시키지 않으면서 학습 샘플을 참여 장치에 효율적으로 전달해야 한다. 데이터세트 분할(Dataset Partitioning)은 프로세스 식별자(Process Identifier), 장치 수(Device Count), 전역 배치 차원(Global Batch Dimension)을 고려해야 한다. 사전 가져오기(Prefetching), 병렬 전처리(Parallel Preprocessing), 조정된 호스트-장치 간 전송(Coordinated Host-to-device Transfer)은 가속기 유휴 시간(Accelerator Idle Time)을 감소시키고 전체 학습 처리량(Overall Training Throughput)을 향상시킬 수 있다.

다중 호스트 학습(Multi-host Training)은 상호 연결된 여러 컴퓨팅 시스템(Interconnected Computing System)에 걸쳐 분산 실행을 확장한다. JAX는 분산 연산이 시작되기 전에 참여 프로세스(Participating Process) 사이의 조정(Coordination)을 확립하기 위해 jax.distributed.initialize()를 제공한다. 신뢰할 수 있는 실행(Reliable Execution)을 위해서는 일관된 소프트웨어 환경(Consistent Software Environment), 호환되는 가속기 구성(Compatible Accelerator Configuration), 적절한 네트워크 연결성(Network Connectivity), 집단 통신 연산에 대한 조정된 참여(Coordinated Participation)가 필요하다.

통신 오버헤드(Communication Overhead)는 다중 장치 학습 효율성(Multi-device Training Efficiency)에 영향을 미치는 주요 요인이다. 기울기 동기화(Gradient Synchronization), 텐서 재분배(Tensor Redistribution), 집단 통신 연산은 상호 연결 대역폭(Interconnect Bandwidth)을 소비하고 지연 시간(Latency)을 발생시킨다. 고속 장치 상호 연결(High-speed Device Interconnect)은 분산 성능(Distributed Performance)을 향상시킬 수 있지만, 실제 확장 성능(Scaling Performance)은 연산 작업 부하(Computational Workload), 통신량(Communication Volume), 메모리 접근 패턴(Memory Access Pattern), 하드웨어 토폴로지(Hardware Topology) 사이의 관계에 따라 달라진다.

혼합 정밀도 연산(Mixed-precision Computation)과 활성화 값 재계산(Activation Rematerialization)은 분산 학습 전략(Distributed Training Strategy)을 보완할 수 있다. 저정밀도 형식(Reduced-precision Format)은 메모리 소비를 감소시키며, 분산 텐서(Distributed Tensor)가 이러한 형식을 사용하는 경우 통신량도 감소시킬 수 있다. 활성화 값 재계산은 추가적인 연산(Additional Computation)을 수행하는 대신 메모리 요구사항을 감소시켜 제한된 가속기 환경(Constrained Accelerator Environment)에서도 더욱 큰 모델이나 배치가 동작할 수 있도록 한다.

성능 평가(Performance Evaluation)는 강한 확장성(Strong Scaling)과 약한 확장성(Weak Scaling)을 구분해야 한다. 강한 확장성은 고정된 작업 부하(Fixed Workload)가 추가적인 장치에 걸쳐 분산될 때의 실행 성능 향상(Execution Improvement)을 측정하는 반면, 약한 확장성은 작업 부하가 장치 수에 비례하여 증가할 때의 성능을 평가한다. 학습 처리량(Training Throughput), 단계별 지연 시간(Step Latency), 메모리 활용률(Memory Utilization), 확장 효율성(Scaling Efficiency)은 분산 실행 동작(Distributed Execution Behavior)에 대한 상호 보완적인 측정 지표(Complementary Measurement)를 제공한다.

정확한 벤치마킹(Accurate Benchmarking)을 위해서는 JAX의 비동기 실행 모델(Asynchronous Execution Model)을 고려해야 한다. 연산이 완료될 때까지 기다리지 않고 함수 호출(Function Call)의 실행 시간을 측정하면 실제 실행 지연 시간(Actual Execution Latency)을 과소평가할 수 있다. 개발자는 block_until_ready()와 같은 적절한 동기화 메커니즘(Synchronization Mechanism)을 사용해야 하며, 서로 다른 장치 구성(Device Configuration)과 병렬화 전략을 비교할 때 초기 컴파일 오버헤드(Initial Compilation Overhead)와 정상 상태 실행(Steady-state Execution)을 구분해야 한다.

분산 검증(Distributed Validation)은 여러 장치와 프로세스에 걸친 평가 지표(Evaluation Metric)의 올바른 집계를 요구한다. 전역 평균(Global Average)을 계산하기 전에 개별 손실(Individual Loss), 올바른 예측(Correct Prediction), 유효 샘플 수를 합산하면 편향된 측정 결과(Biased Measurement)를 방지하는 데 도움이 된다. 또한 검증 작업 부하(Validation Workload)는 중복된 샘플(Duplicated Sample)이 보고된 결과에 영향을 미치지 않도록 해야 하며, 특히 데이터세트 크기(Dataset Size)가 분산 배치 크기(Distributed Batch Size)로 균등하게 나누어지지 않는 경우 이러한 고려가 중요하다.

다중 장치 환경에서의 체크포인트 관리(Checkpointing)는 분산된 모델 매개변수(Distributed Model Parameter)와 최적화기 상태의 논리적 구조(Logical Structure)를 보존해야 한다. Orbax는 샤딩된 JAX 배열(Sharded JAX Array)의 체크포인트 관리와 복원(Restoration)을 지원한다. 개발자는 복원된 배열(Restored Array)이 의도된 장치 메시와 분할 구성(Partitioning Configuration)에 호환되는지 검증해야 하며, 특히 서로 다른 수의 가속기를 가진 시스템 사이에서 체크포인트(Checkpoint)를 전송할 때 이러한 검증이 중요하다.

다중 장치 학습은 검증된 단일 장치 구현(Validated Single-device Implementation)에서 시작하여 추가적인 가속기로 확장하는 방식으로 점진적으로 도입해야 한다. 손실 값(Loss Value), 기울기 통계(Gradient Statistics), 매개변수 갱신, 검증 결과(Validation Result)를 비교하면 동기화 오류(Synchronization Error) 또는 분할 오류(Partitioning Error)를 식별하는 데 도움이 된다. 통제된 확장 실험(Controlled Scaling Experiment)은 추가적인 연산 자원(Additional Computational Resources)이 운영 비용(Operational Cost) 대비 의미 있는 성능 향상을 제공하는지도 확인할 수 있도록 한다.

궁극적으로 JAX의 다중 장치 학습은 함수형 연산(Functional Computation), 명시적 배열 샤딩(Explicit Array Sharding), 집단 통신(Collective Communication), Flax 모델 구성(Flax Model Construction), Optax 최적화(Optax Optimization), 분산 체크포인트 관리(Distributed Checkpointing)를 확장 가능한 학습 워크플로우(Scalable Learning Workflow)로 통합한다. 이러한 기능은 단일 호스트 및 다중 호스트 컴퓨팅 환경(Single-host and Multi-host Computing Environment)에 걸쳐 고성능 이미지 분류(High-performance Image Classification), 대규모 트랜스포머 학습(Large-scale Transformer Training), 고급 인공지능 개발(Advanced AI Development)을 위한 기반을 확립한다.
