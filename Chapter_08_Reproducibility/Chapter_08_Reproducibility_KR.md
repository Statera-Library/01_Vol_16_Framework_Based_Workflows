**Volume 16. Framework Based Workflows**

# 08. Reproducibility

## 08.00 Reproducibility Principles

![](images/image1.png){width="7.268055555555556in" height="7.268055555555556in"}

재현성(Reproducibility)은 명확하게 정의된 조건에서 실험 결과를 재생성하고, 검증하며, 체계적으로 비교할 수 있도록 보장하는 인공지능 공학(Artificial Intelligence Engineering)의 기본 원칙이다. 프레임워크 기반 워크플로(Framework-Based Workflow)에서 재현성은 동일한 학습 스크립트(Training Script)를 여러 번 실행하는 것 이상의 의미를 가진다. 모델 수명주기(Model Lifecycle) 전반에 걸쳐 데이터, 소스 코드, 구성 설정, 컴퓨팅 환경, 무작위 과정 및 평가 절차를 일관되게 관리해야 한다.

재현 가능한 인공지능 워크플로(Reproducible AI Workflow)는 연구자와 엔지니어가 관찰된 성능 향상이 의미 있는 아키텍처 변경, 최적화 전략 또는 통제되지 않은 실험 변동에서 비롯되었는지를 판단할 수 있도록 한다. 재현성이 확보되지 않으면 정확도(Accuracy), 학습 손실(Training Loss), 수렴 속도(Convergence Speed), 일반화 성능(Generalization Performance)의 차이가 실제 방법론적 개선이 아닌 숨겨진 환경적 요인에서 발생할 수 있다. 따라서 재현성은 신뢰할 수 있는 기술적 의사결정(Technical Decision-Making)의 기반을 확립한다.

재현성은 상호 보완적인 여러 수준의 실험 일관성(Experimental Consistency)을 통해 이해할 수 있다. 정확한 재현성(Exact Reproducibility)은 통제된 조건에서 동일한 수치적 출력을 재생성하는 것을 목표로 하며, 통계적 재현성(Statistical Reproducibility)은 반복 실험에서 비교 가능한 성능 분포를 확보하는 데 중점을 둔다. 기능적 재현성(Functional Reproducibility)은 컴퓨팅 환경이나 하드웨어 아키텍처가 다르더라도 허용 오차 범위 내에서 일관된 모델 동작을 유지하는 것을 강조한다.

무작위성(Randomness)은 재현 가능한 기계학습 워크플로(Machine Learning Workflow)를 구현하는 데 있어 주요 과제 중 하나이다. 신경망 초기화(Neural Network Initialization), 데이터셋 셔플링(Dataset Shuffling), 확률적 최적화(Stochastic Optimization), 드롭아웃(Dropout), 데이터 증강(Data Augmentation), 샘플링(Sampling) 절차는 실험 결과에 변동성을 발생시킨다. 난수 시드(Random Seed)를 제어하면 일관된 초기 조건과 난수 시퀀스(Random Number Sequence)를 설정할 수 있으며, 학습 실행 간의 의도하지 않은 차이를 줄이고 실험 비교 가능성을 향상할 수 있다.

다양한 인공지능 프레임워크(AI Framework)는 무작위성을 관리하기 위한 서로 다른 메커니즘을 제공한다. TensorFlow와 PyTorch는 프레임워크 수준의 난수 시드 설정을 지원하며, JAX는 함수형 프로그래밍 모델(Functional Programming Model) 내에서 명시적인 의사 난수 생성기 키(Pseudorandom Number Generator Key)를 사용한다. 재현 가능한 워크플로는 Python, NumPy, 데이터 로딩 작업자(Data Loading Worker), 외부 전처리 라이브러리(Preprocessing Library)에서 발생하는 무작위성도 고려해야 한다. 따라서 시드 관리(Seed Management)는 전체 실행 파이프라인(Execution Pipeline)에 걸쳐 통합적으로 이루어져야 한다.

결정론적 실행(Deterministic Execution)은 재현성을 확보하기 위한 또 다른 중요한 원칙이다. 일부 병렬 연산(Parallel Operation), GPU 커널(GPU Kernel), 수치 축약 알고리즘(Numerical Reduction Algorithm)은 실행 순서의 차이로 인해 미세하게 다른 결과를 생성할 수 있다. 결정론적 학습 설정(Deterministic Training Settings)은 가능한 경우 예측 가능한 컴퓨팅 구현 방식을 선택하여 이러한 변동 요인을 제한한다. 그러나 결정론적 실행은 계산 오버헤드(Computational Overhead)를 증가시키거나 최적화된 연산(Optimized Operation)의 사용을 제한할 수 있다.

하드웨어 차이(Hardware Differences)는 재현 가능한 인공지능 개발에 추가적인 복잡성을 발생시킨다. CPU, GPU, TPU 및 특수 가속기(Specialized Accelerator)는 부동소수점 연산(Floating-Point Arithmetic), 행렬 연산(Matrix Operation), 병렬 계산(Parallel Computation)을 서로 다른 방식으로 구현할 수 있다. 동일한 소스 코드(Source Code)와 난수 시드를 사용하더라도 학습 과정에서 수치적 불일치(Numerical Discrepancy)가 누적될 수 있다. 따라서 재현성 요구사항(Reproducibility Requirements)은 지원되는 하드웨어 구성과 허용 가능한 수치적 오차 범위를 명확하게 정의해야 한다.

소프트웨어 환경 일관성(Software Environment Consistency) 역시 매우 중요하다. 인공지능 프레임워크는 상호 연결된 다양한 소프트웨어 구성요소에 의존하기 때문이다. Python 버전, 프레임워크 릴리스(Framework Release), 수치 계산 라이브러리(Numerical Library), GPU 드라이버, CUDA 툴킷(Toolkit), 가속 라이브러리(Acceleration Library)는 모델 실행에 영향을 미칠 수 있다. Conda, pip 의존성 명세(Dependency Specification), Docker 이미지를 활용한 환경 고정(Environment Locking)은 실험을 재구성하는 데 필요한 소프트웨어 조건을 보존하고 예상하지 못한 호환성 문제를 최소화하는 데 도움이 된다.

재현 가능한 환경(Reproducible Environment)은 직접 의존성(Direct Dependency)과 간접 의존성(Indirect Dependency)을 모두 기록해야 한다. 주요 프레임워크 버전만 기록하는 것은 충분하지 않을 수 있다. 지원 라이브러리의 변경이 전처리 동작(Preprocessing Behavior), 수치 정밀도(Numerical Precision), 최적화 성능(Optimization Performance)에 영향을 미칠 수 있기 때문이다. 의존성 잠금 파일(Dependency Lock File), 컨테이너 이미지 식별자(Container Image Identifier), 시스템 정보(System Information), 하드웨어 사양(Hardware Specification)은 각 실험과 관련된 컴퓨팅 환경을 더욱 포괄적으로 설명할 수 있도록 한다.

데이터 버전 관리(Data Versioning)는 인공지능 워크플로의 입력 수준에서 일관성을 확립한다. 학습 결과는 데이터셋 구성(Dataset Composition), 주석 품질(Annotation Quality), 전처리 절차(Preprocessing Procedure), 특징 변환(Feature Transformation), 샘플 분포(Sample Distribution)에 의존한다. 데이터셋의 사소한 변경도 모델 성능을 크게 변화시킬 수 있다. 따라서 각 실험은 데이터 출처, 변환 이력(Transformation History), 분할 정의(Partition Definition), 관련 검증 정보를 포함하는 식별 가능한 데이터셋 버전(Dataset Version)을 참조해야 한다.

데이터셋 분할(Dataset Partitioning) 역시 실험 실행 전반에 걸쳐 재현 가능하게 유지되어야 한다. 학습 데이터셋(Training Dataset), 검증 데이터셋(Validation Dataset), 테스트 데이터셋(Test Dataset)은 문서화된 절차를 통해 생성하고, 안정적인 샘플 식별자(Sample Identifier) 또는 버전이 관리되는 분할 명세 파일(Split Manifest)을 사용하여 보존해야 한다. 적절한 제어 없이 데이터셋 분할을 재생성하면 데이터 누출(Data Leakage)이나 일관되지 않은 평가 조건이 발생할 수 있다. 신뢰할 수 있는 분할 관리(Partition Management)는 비교 대상 모델들이 동등한 실험적 근거를 바탕으로 평가되도록 보장한다.

소스 코드 버전 관리(Source Code Versioning)는 모델 아키텍처(Model Architecture), 학습 알고리즘(Training Algorithm), 전처리 함수(Preprocessing Function), 평가 구현(Evaluation Implementation)에 대한 추적성(Traceability)을 제공한다. Git을 활용하면 엔지니어는 실험 결과를 특정 저장소 커밋(Repository Commit)과 연결하고 시간에 따른 변경 사항을 추적할 수 있다. 재현 가능한 실험은 변경 가능한 브랜치 이름(Branch Name)이나 저장소 위치에만 의존하지 않고, 관련된 미커밋 변경 사항(Uncommitted Changes)이 존재하는 경우 이를 포함하여 정확한 코드 리비전(Code Revision)을 보존해야 한다.

구성 기반 학습(Configuration-Driven Training)은 실험 매개변수(Experimental Parameter)를 구현 로직(Implementation Logic)과 분리함으로써 재현성을 향상한다. 학습률(Learning Rate), 배치 크기(Batch Size), 최적화 알고리즘 설정(Optimizer Settings), 모델 차원(Model Dimension), 데이터 증강 정책(Augmentation Policy), 학습 기간(Training Duration), 평가 임계값(Evaluation Threshold)은 구조화된 구성 파일(Configuration File)을 통해 관리할 수 있다. 각 실행에서 최종적으로 확정된 전체 구성 설정(Resolved Configuration)을 보존하면 엔지니어가 소스 코드를 수동으로 수정하지 않고도 실험 조건을 재구성할 수 있다.

모델 체크포인트(Model Checkpoint)는 재현 가능한 학습 워크플로에서 연속성(Continuity)과 복구 기능(Recovery Capability)을 제공한다. 완전한 학습 체크포인트(Training Checkpoint)는 모델 매개변수(Model Parameter), 최적화 알고리즘 상태(Optimizer State), 학습률 스케줄러 상태(Learning Rate Scheduler State), 난수 생성기 상태(Random Number Generator State), 학습 진행 정보(Training Progress Information)를 포함할 수 있다. 해당하는 경우 데이터 샘플러(Data Sampler)와 혼합 정밀도(Mixed Precision)의 관련 상태를 보존하는 것도 중요하다. 모델 가중치(Model Weight)만으로는 중단된 학습 궤적(Training Trajectory)을 충실하게 재현하기에 일반적으로 충분하지 않다.

실험 추적(Experiment Tracking)은 재현성과 체계적인 성능 분석(Systematic Performance Analysis)을 연결한다. 학습 지표(Training Metric), 검증 결과(Validation Result), 구성 매개변수(Configuration Parameter), 환경 정보(Environment Information), 데이터셋 식별자(Dataset Identifier), 모델 산출물(Model Artifact)은 고유한 실험 식별자(Experiment Identifier)와 연결되어야 한다. 구조화된 실험 추적 시스템(Structured Experiment Tracking System)은 엔지니어가 예상하지 못한 결과를 조사하고, 과거 실험을 비교하며, 방법론적 변경과 측정된 성능 차이 사이의 관계를 확립할 수 있도록 한다.

재현 가능한 평가(Reproducible Evaluation)는 일관된 평가지표 정의(Metric Definition), 전처리 절차, 추론 설정(Inference Settings), 의사결정 임계값(Decision Threshold), 집계 방법(Aggregation Method)을 요구한다. 평가 스크립트(Evaluation Script)는 학습 구현과 함께 버전 관리되어야 하며, 가능한 경우 기록된 실험 산출물(Experimental Artifact)로부터 직접 보고서를 생성해야 한다. 반복 실험(Repeated Trial)과 통계적 요약(Statistical Summary)은 단일 학습 실행에서 가장 우수한 결과만을 선택적으로 보고하는 것보다 모델 신뢰성(Model Reliability)에 대한 더욱 강력한 근거를 제공한다.

산업용 인공지능 워크플로(Industrial AI Workflow)에서 재현성은 품질 보증(Quality Assurance), 규제 관련 문서화(Regulatory Documentation), 협업 엔지니어링(Collaborative Engineering), 장애 원인 조사(Failure Investigation), 장기적인 시스템 유지보수(System Maintenance)를 지원한다. 재현성의 실질적인 목표는 반드시 모든 컴퓨팅 플랫폼에서 동일한 수치적 동작을 확보하는 것이 아니라, 투명하고 검증 가능한 실험 재구성(Experimental Reconstruction)을 실현하는 것이다. 무작위성 제어(Randomness Control), 결정론적 설정(Deterministic Settings), 환경 고정(Environment Locking), 데이터 및 코드 버전 관리(Data and Code Versioning), 구성 관리(Configuration Management), 자동화된 보고서 생성(Automated Reporting)을 통합함으로써 재현성을 지속적인 공학적 실천 체계(Continuous Engineering Discipline)로 확립할 수 있다.

## 08.01 Random Seed Control [w/Code]

![](images/image2.png){width="7.268055555555556in" height="7.268055555555556in"}

난수 시드 제어(Random Seed Control)는 인공지능(Artificial Intelligence, AI) 및 기계학습(Machine Learning, ML) 워크플로우에서 재현성(Reproducibility)을 확보하기 위한 기본적인 엔지니어링 기법이다. 모델 개발 과정에서 수행되는 매개변수 초기화(Parameter Initialization), 데이터셋 분할(Dataset Partitioning), 샘플 셔플링(Sample Shuffling), 데이터 증강(Data Augmentation), 확률적 최적화(Stochastic Optimization) 등 많은 연산은 난수 생성(Random Number Generation)에 의존한다. 무작위성(Randomness)을 명시적으로 제어하지 않으면 동일한 학습 파이프라인(Training Pipeline)을 반복적으로 실행하더라도 서로 다른 결과가 생성될 수 있다.

난수 시드(Random Seed)는 의사 난수 생성기(Pseudorandom Number Generator, PRNG)의 내부 상태를 초기화하는 데 사용되는 초깃값이다. 실제 무작위 과정과 달리 의사 난수 생성기는 수학적 알고리즘(Mathematical Algorithm)을 통해 난수 시퀀스(Random Sequence)를 생성한다. 동일한 알고리즘, 초기 시드(Initial Seed), 연산 순서(Sequence of Operations)가 유지되면 생성된 값을 재현할 수 있다. 이러한 특성을 통해 개발자는 반복적인 학습 실행 과정에서 통제된 실험 환경(Controlled Experimental Environment)을 구축할 수 있다.

무작위성(Randomness)은 신경망 초기화(Neural Network Initialization)에서 중요한 역할을 수행한다. 모델 매개변수(Model Parameters)는 일반적으로 안정적인 기울기 전파(Gradient Propagation)와 효과적인 최적화(Optimization)를 지원하도록 설계된 확률분포(Probability Distribution)를 사용하여 초기화된다. 서로 다른 초기 매개변수 값은 최적화 과정을 손실 지형(Loss Landscape)의 서로 다른 영역으로 유도할 수 있다. 초기화 시드(Initialization Seed)를 제어하면 초기 가중치(Initial Weights)에서 발생하는 불필요한 변동 없이 모델 아키텍처(Model Architecture)의 변경 효과를 분석할 수 있다.

데이터셋 분할(Dataset Partitioning)은 난수 시드 제어의 또 다른 중요한 적용 영역이다. 학습 데이터셋(Training Dataset), 검증 데이터셋(Validation Dataset), 테스트 데이터셋(Test Dataset)은 일반적으로 무작위 샘플링(Random Sampling) 절차를 통해 구성된다. 고정된 시드(Fixed Seed) 없이 데이터셋을 분할하면 각 실험에서 서로 다른 샘플을 사용하여 모델을 평가할 수 있다. 이러한 불일치는 성능 비교(Performance Comparison)의 신뢰성을 저하시키며, 성능 향상이 모델 설계(Model Design)에서 비롯된 것인지 데이터셋 구성(Dataset Composition)에서 비롯된 것인지 판단하기 어렵게 만든다.

난수 시드 관리(Random Seed Management)는 AI 프로젝트의 초기 단계부터 시작되어야 한다. 사전에 정의된 시드(Predefined Seed)는 실험 구성(Experiment Configuration)에 포함되어야 하며, 데이터셋 구성, 모델 초기화(Model Initialization), 학습 실행(Training Execution) 이전에 적용되어야 한다. 이러한 연산이 이미 수행된 이후에 무작위성을 제어하더라도 이전 결과를 재현할 수 없다. 따라서 시드 초기화(Seed Initialization)는 프로젝트 시작 절차(Project Startup Procedure)의 표준 구성 요소로 취급되어야 한다.

파이썬(Python)은 random.seed() 함수를 통해 의사 난수 생성(Pseudorandom Number Generation)을 지원하는 내장 random 모듈(Built-in Random Module)을 제공한다. 시드를 설정하면 무작위 샘플링(Random Sampling), 시퀀스 셔플링(Sequence Shuffling), 확률 기반 선택(Probability-based Selection)과 같은 연산에 대해 재현 가능한 초기 상태를 설정할 수 있다. 그러나 파이썬의 random 모듈은 수치 계산 라이브러리(Numerical Computing Library) 또는 딥러닝 프레임워크(Deep Learning Framework)가 독립적으로 관리하는 난수 생성기를 자동으로 제어하지 않는다.

넘파이(NumPy)는 수치 샘플링 함수(Numerical Sampling Functions)를 통해 추가적인 무작위성의 원천을 제공한다. 전통적인 구현 방식에서는 numpy.random.seed()를 사용하여 전역 난수 상태(Global Random State)를 초기화하지만, 현대적인 구현 방식에서는 명시적인 생성기 인스턴스(Explicit Generator Instance)를 생성하기 위해 numpy.random.default_rng()를 사용하는 방식을 일반적으로 선호한다. 명시적 생성기(Explicit Generator)는 개별 파이프라인 구성 요소가 독립적이고 재현 가능한 난수 시퀀스를 유지할 수 있도록 하여 모듈성(Modularity)을 향상시킨다.

텐서플로(TensorFlow)와 케라스(Keras)는 모델 구성 및 학습 과정에서 무작위성을 제어하기 위한 통합 메커니즘(Integrated Mechanism)을 제공한다. tf.keras.utils.set_random_seed() 함수는 파이썬, 넘파이의 전역 난수 상태, 텐서플로의 난수 시드를 함께 초기화한다. 텐서플로는 난수 생성 인터페이스(Random Number Generation Interface)를 통해 전역 시드(Global Seed)와 연산 수준 시드(Operation-level Seed)도 지원한다. 이러한 메커니즘은 일관된 초기화, 확률적 계층(Stochastic Layer), 무작위 텐서 연산(Random Tensor Operation)을 구현하는 데 기여한다.

텐서플로는 상태 기반 난수 연산(Stateful Random Operation)과 무상태 난수 연산(Stateless Random Operation)을 구분한다. 상태 기반 연산은 변화하는 난수 상태(Random State)를 유지하거나 이에 의존하므로 실행 순서(Execution Order)가 생성되는 값에 영향을 미칠 수 있다. 무상태 연산은 변경 가능한 전역 난수 상태(Mutable Global Random State)에 의존하지 않고 명시적으로 제공된 시드로부터 난수를 생성한다. tf.random.stateless_uniform()과 같은 함수는 재현 가능한 전처리(Preprocessing) 및 데이터 증강 파이프라인(Augmentation Pipeline)을 구성하는 데 특히 유용하다.

파이토치(PyTorch)에서는 torch.manual_seed() 함수를 통해 지원되는 CPU 및 CUDA 장치의 난수 생성을 초기화할 수 있다. 명시적인 장치 수준 관리(Device-level Management)가 필요한 경우 추가적인 CUDA 전용 시드 함수(CUDA-specific Seed Function)를 사용할 수 있다. 또한 파이토치는 개발자가 독립적인 난수 생성기를 샘플링(Sampling) 및 데이터 로딩(Data Loading) 연산과 연결할 수 있도록 torch.Generator 객체를 제공한다. 이러한 유연성(Flexibility)은 재현 가능하고 모듈화된 학습 아키텍처(Modular Training Architecture)를 지원한다.

파이토치 데이터로더(DataLoader) 워크플로우에서는 데이터 로딩이 여러 작업자 프로세스(Worker Process)를 통해 수행되는 경우가 많으므로 특별한 주의가 필요하다. 무작위 변환(Random Transformation)의 의도하지 않은 중복을 방지하기 위해 각 작업자에는 적절하게 파생된 난수 시드(Derived Random Seed)가 할당되어야 한다. 작업자 초기화 함수(Worker Initialization Function)는 해당 작업자에 할당된 파이토치 시드를 사용하여 파이썬과 넘파이의 난수 상태를 초기화할 수 있다. 명시적 생성기를 사용하면 샘플 순서(Sample Ordering)의 재현성도 제어할 수 있다.

잭스(JAX)는 명시적인 의사 난수 생성기 키(Pseudorandom Number Generator Key)를 통해 무작위성을 관리하는 근본적으로 다른 접근 방식을 채택한다. 변경 가능한 전역 난수 상태에 주로 의존하는 대신 jax.random.key()와 같은 함수를 사용하여 생성된 키(Key)를 통해 무작위성을 표현한다. 이러한 키는 난수 연산에 직접 전달되므로 무작위성이 함수형 계산(Functional Computation)의 명시적인 구성 요소가 된다. 이를 통해 복잡한 학습 파이프라인 내부의 투명성(Transparency)을 향상시킬 수 있다.

잭스의 난수 키(Random Key)는 동일한 키를 반복적으로 사용하면 동일한 연산에서 동일한 난수 출력(Random Output)이 생성되므로 신중하게 관리되어야 한다. jax.random.split() 함수는 개별 확률적 연산(Stochastic Operation)을 위한 새로운 키를 생성하며, jax.random.fold_in() 함수는 추가적인 정수 식별자(Integer Identifier)를 키 생성 과정에 반영한다. 이러한 메커니즘은 매개변수 초기화, 드롭아웃(Dropout), 데이터 증강, 분산 계산(Distributed Computation)을 위한 독립적인 난수 스트림(Random Stream)을 지원한다.

플랙스(Flax)는 신경망 모듈(Neural Network Module)이 이름이 지정된 난수 생성기 스트림(Named Random Number Generator Stream)을 전달받을 수 있도록 잭스의 무작위성 관리 모델을 확장한다. 따라서 매개변수 초기화와 드롭아웃을 서로 다른 키와 연결할 수 있다. 이러한 분리는 확률적 연산 사이에서 발생하는 의도하지 않은 의존성(Unintended Dependency)을 감소시켜 재현성을 향상시킨다. 명시적인 키 관리(Explicit Key Management)는 함수형 모델 아키텍처(Functional Model Architecture)에서 예상하지 못한 학습 동작을 조사하는 과정도 단순화한다.

데이터 증강(Data Augmentation)은 컴퓨터 비전(Computer Vision) 학습 워크플로우에 상당한 수준의 무작위성을 도입한다. 무작위 자르기(Random Cropping), 회전(Rotation), 수평 반전(Horizontal Flipping), 색상 조정(Color Adjustment), 잡음 주입(Noise Injection)과 같은 연산은 다양한 학습 샘플(Training Sample)을 생성한다. 재현 가능한 데이터 증강을 구현하려면 이러한 변환을 담당하는 난수 생성기를 제어해야 한다. 고정된 시드는 모든 샘플에 동일한 변환을 강제하는 것이 아니라 데이터 증강 시퀀스(Augmentation Sequence)를 재현할 수 있도록 사용되어야 한다.

확률적 정규화 기법(Stochastic Regularization Technique) 역시 제어된 무작위성에 의존한다. 드롭아웃(Dropout)은 학습 과정에서 선택된 신경망 활성값(Neural Network Activation)을 무작위로 비활성화하며, 확률적 깊이(Stochastic Depth)는 네트워크 구성 요소를 선택적으로 우회한다. 이러한 메커니즘은 모델 최적화 과정에 구조화된 변동성(Structured Variation)을 도입하여 일반화 성능(Generalization Performance)을 향상시킨다. 시드 제어를 통해 학습 반복 과정에서 생성되는 유익한 다양성(Diversity)을 제거하지 않으면서도 확률적 동작의 재현성을 유지할 수 있다.

난수 시드 제어는 분산 학습 환경(Distributed Training Environment)에서 더욱 복잡해진다. 여러 GPU, 가속기 장치(Accelerator Device), 컴퓨팅 노드(Computing Node)가 확률적 연산을 동시에 실행할 수 있기 때문이다. 모든 프로세스에 동일한 난수 스트림을 할당하면 바람직하지 않은 상관관계(Undesirable Correlation)가 발생할 수 있다. 분산 워크플로우(Distributed Workflow)는 공통 실험 시드(Common Experiment Seed)를 설정하는 동시에 각 연산의 목적에 따라 적절한 프로세스별 시드(Process-specific Seed), 장치별 시드(Device-specific Seed), 작업자별 시드(Worker-specific Seed)를 파생해야 한다.

분산 학습에서는 모델 초기화와 데이터 샘플링에 서로 다른 시드 정책(Seed Policy)이 필요할 수 있다. 모델 복제본(Model Replica)은 일반적으로 일관된 초기 매개변수를 필요로 하지만, 확률적 데이터 증강(Stochastic Data Augmentation)과 특정 학습 연산은 독립적인 난수 스트림을 활용하는 것이 유리하다. 분산 샘플러(Distributed Sampler)는 샘플 분할(Sample Partitioning)과 에포크 기반 셔플링(Epoch-dependent Shuffling)도 조정해야 한다. 이러한 책임을 분리하면 동등한 분산 구성에서 재현 가능한 실행을 유지하면서 의도하지 않은 중복을 방지할 수 있다.

고정된 난수 시드가 완전히 결정론적인 학습(Deterministic Training)을 자동으로 보장하는 것은 아니다. 병렬 계산(Parallel Computation), 부동소수점 연산(Floating-point Arithmetic), 비동기 실행(Asynchronous Execution), 비결정론적 가속기 커널(Non-deterministic Accelerator Kernel)은 난수 시퀀스가 제어되더라도 수치적 차이(Numerical Difference)를 발생시킬 수 있다. 텐서플로, 파이토치, 잭스는 결정론적 실행(Deterministic Execution)과 관련하여 서로 다른 메커니즘과 한계를 가진다. 따라서 시드 제어는 적절한 결정론적 학습 설정(Deterministic Training Settings)과 결합되어야 한다.

재현 가능한 학습 재개(Reproducible Training Resumption)를 구현하려면 초기 시드뿐만 아니라 난수 생성기의 상태(Random Generator State)도 보존해야 한다. 초기 시드를 사용하여 실험을 다시 시작하더라도 중단 이전에 도달했던 난수 시퀀스의 위치가 반드시 복원되는 것은 아니다. 체크포인트(Checkpoint)는 관련 난수 생성기 상태, 최적화기 상태(Optimizer State), 학습 진행 상태(Training Progress), 샘플러 정보(Sampler Information)를 보존해야 한다. 잭스 기반 워크플로우 역시 후속 연산에 필요한 현재 난수 키를 보존해야 한다.

실험 추적 시스템(Experiment Tracking System)은 모델 구성(Model Configuration), 데이터셋 버전(Dataset Version), 프레임워크 버전(Framework Version), 평가 결과(Evaluation Result)와 함께 난수 시드를 기록해야 한다. 최종 성능 지표(Performance Metric)만 기록하는 것은 실험 재현에 필요한 충분한 정보를 제공하지 못한다. 시드 값(Seed Value)과 시드 파생 정책(Seed Derivation Policy)은 JSON 또는 YAML 구성 파일(Configuration File)에 저장할 수 있으며, MLflow, Weights & Biases 또는 사용자 정의 로깅 시스템(Custom Logging System)을 통해 관리되는 실험 기록(Experiment Record)과 연결할 수 있다.

고정된 시드는 디버깅(Debugging)과 통제된 비교(Controlled Comparison)에 유용하지만, 과학적 평가(Scientific Evaluation)가 단일 시드(Single Seed)에만 의존해서는 안 된다. 특정 초기화 또는 샘플링 시퀀스로 인해 모델이 비정상적으로 높거나 낮은 성능을 나타낼 수 있기 때문이다. 사전에 정의된 여러 시드(Multiple Predefined Seeds)를 사용하여 평가하고 평균(Mean), 표준편차(Standard Deviation), 성능 분포(Performance Distribution)를 보고하면 모델 안정성(Model Stability)과 일반화 성능을 더욱 신뢰성 있게 이해할 수 있다.

난수 시드 선택(Random Seed Selection)은 최종 테스트 성능(Final Test Performance)과 독립적으로 이루어져야 한다. 가장 높은 평가 점수(Evaluation Score)를 생성하는 시드를 반복적으로 탐색하는 행위는 선택 편향(Selection Bias)을 유발하고 모델 품질(Model Quality)을 과장할 수 있다. 비교 실험(Comparative Experiment)에서는 적절한 경우 일관된 데이터셋 분할과 사전에 정의된 시드 집합(Predefined Seed Set)을 사용해야 한다. 실험의 무작위성 관리 정책(Randomness Management Policy)에 대한 모든 변경 사항은 투명성과 과학적 타당성(Scientific Validity)을 유지하기 위해 문서화되어야 한다.

잘 설계된 프레임워크 기반 워크플로우(Framework-based Workflow)는 시드 구성(Seed Configuration)을 중앙에서 관리하는 동시에 개별 구성 요소가 독립적인 난수 스트림을 유지할 수 있도록 한다. 텐서플로, 파이토치, 잭스는 서로 다른 방식으로 무작위성을 구현하지만 근본적인 엔지니어링 목표(Engineering Objective)는 동일하다. 시드 관리와 결정론적 실행, 체크포인팅(Checkpointing), 실험 추적(Experiment Tracking), 환경 고정(Environment Locking), 버전 관리(Version Control)를 통합함으로써 AI 개발 조직은 신뢰할 수 있고 감사 가능한 학습 파이프라인(Auditable Training Pipeline)을 구축할 수 있다.

## 08.02 Deterministic Training Settings [w/Code]

![](images/image3.png){width="7.268055555555556in" height="7.268055555555556in"}

결정론적 학습 설정(Deterministic Training Settings)은 재현 가능한 인공지능(Artificial Intelligence, AI) 및 기계학습(Machine Learning, ML) 워크플로우를 구축하는 데 필수적이다. 결정론적 실행(Deterministic Execution)은 동일한 입력, 초기 상태(Initial State), 실행 조건(Execution Condition)에서 동일한 출력이 생성되는 계산 동작을 의미한다. 딥러닝(Deep Learning)에서 이러한 동작을 구현하려면 난수 시드(Random Seed)를 제어하는 것 이상의 조치가 필요하다. 수치 연산(Numerical Operation), 하드웨어 가속(Hardware Acceleration), 병렬 실행(Parallel Execution)이 추가적인 변동성을 유발할 수 있기 때문이다.

난수 시드 제어(Random Seed Control)는 매개변수 초기화(Parameter Initialization), 데이터 샘플링(Data Sampling), 데이터 증강(Data Augmentation), 확률적 정규화(Stochastic Regularization)를 위한 재현 가능한 의사 난수 시퀀스(Pseudorandom Number Sequence)를 설정한다. 그러나 동일한 난수 시퀀스가 반드시 동일한 학습 결과를 보장하는 것은 아니다. 결정론적 학습은 계산 연산의 실행 방식, 중간값(Intermediate Value)의 계산 방식, 학습 파이프라인(Training Pipeline) 전체에서 병렬 처리 자원(Parallel Processing Resource)이 상호작용하는 방식을 제어함으로써 무작위성 제어(Randomness Control)의 범위를 확장한다.

비결정론적 동작(Non-deterministic Behavior)은 병렬 수치 계산(Parallel Numerical Computation)에서 빈번하게 발생한다. 현대적인 GPU와 기타 가속기(Accelerator)는 처리량(Throughput)을 극대화하기 위해 수천 개의 계산 연산을 동시에 실행한다. 여러 실행 스레드(Execution Thread)가 하나의 공유 수치 결과(Shared Numerical Result)에 기여할 때 실행 순서(Execution Order)는 실행마다 달라질 수 있다. 부동소수점 연산(Floating-point Arithmetic)은 연산 순서에 민감하므로 이러한 변동은 작은 수치적 차이(Numerical Difference)를 발생시킬 수 있다.

부동소수점 덧셈(Floating-point Addition)은 수치가 유한 정밀도(Finite Precision)로 표현되기 때문에 엄밀한 결합법칙(Associative Law)을 만족하지 않는다. 따라서 중간 결과(Intermediate Result)가 누적되는 순서를 변경하면 최종 수치가 달라질 수 있다. 이러한 차이는 대부분 매우 작지만, 반복적인 기울기 계산(Gradient Calculation)과 매개변수 갱신(Parameter Update)을 통해 학습 과정 전체에서 증폭될 수 있다. 결과적으로 동일한 모델 구성(Model Configuration)에서도 다소 다른 매개변수 분포(Parameter Distribution)로 수렴할 수 있다.

GPU 가속 라이브러리(GPU Acceleration Library)는 합성곱(Convolution), 행렬 곱셈(Matrix Multiplication), 풀링(Pooling), 기울기 계산(Gradient Computation)과 같은 연산을 위한 여러 알고리즘을 제공한다. 일부 알고리즘은 비결정론적 실행을 허용하면서 계산 효율성(Computational Efficiency)을 우선시한다. 다른 알고리즘은 일관된 연산 순서를 강제하거나 대체 계산 전략(Alternative Computational Strategy)을 사용한다. 결정론적 학습 설정은 지원되는 실행 조건에서 재현 가능한 동작을 제공하는 구현 방식으로 알고리즘 선택(Algorithm Selection)을 제한한다.

텐서플로(TensorFlow)는 결정론적 실행을 구성하기 위한 명시적인 메커니즘(Explicit Mechanism)을 제공한다. tf.config.experimental.enable_op_determinism() 함수는 지원되는 텐서플로 연산이 결정론적으로 실행되도록 설정한다. 이러한 설정은 파이썬(Python), 넘파이(NumPy), 텐서플로 전반에서 일관된 무작위성 제어를 확립하기 위해 tf.keras.utils.set_random_seed()와 결합되어야 한다. 두 메커니즘을 함께 사용하면 확률적 연산(Stochastic Operation)과 계산 변동성(Computational Variability)을 모두 제어할 수 있다.

텐서플로에서 결정론적 연산(Deterministic Operation)을 활성화하면 tf.data를 사용하여 구성된 입력 파이프라인(Input Pipeline)의 동작에 영향을 줄 수 있다. 병렬 매핑(Parallel Mapping), 비동기 전처리(Asynchronous Preprocessing), 무작위 변환(Random Transformation)은 실행 방식에 따른 변동성을 발생시킬 수 있다. 결정론적 실행 설정은 일관된 출력 순서(Output Ordering)를 유지하는 데 도움이 된다. 다만 특정 상태 기반 연산(Stateful Operation)은 직렬화(Serialization) 또는 대체 구현(Alternative Implementation)을 필요로 할 수 있으며, 이로 인해 데이터 파이프라인 처리량(Data Pipeline Throughput)이 감소할 수 있다.

텐서플로는 결정론적 학습 파이프라인에서 특히 유용한 무상태 난수 연산(Stateless Random Operation)도 제공한다. tf.random.stateless_normal()과 tf.random.stateless_uniform() 같은 함수는 명시적으로 제공된 시드로부터 난수를 생성한다. 샘플 식별자(Sample Identifier)와 학습 단계(Training Step)를 기반으로 시드를 일관되게 파생하면 관련 없는 다른 난수 연산의 실행 순서에 의존하지 않으면서도 데이터 증강 결과(Augmentation Result)의 재현성을 유지할 수 있다.

파이토치(PyTorch)는 torch.use_deterministic_algorithms(True) 함수를 통해 결정론적 실행을 지원한다. 이러한 구성은 지원되는 연산에서 결정론적 구현(Deterministic Implementation)을 사용할 수 있는 경우 해당 구현을 사용하도록 지정한다. 특정 연산에 결정론적 구현이 존재하지 않으면 파이토치는 비결정론적 알고리즘을 암묵적으로 실행하는 대신 오류(Error)를 발생시킬 수 있다. 이러한 동작은 엄격한 재현성(Strict Reproducibility)을 저해하는 계산 구성 요소(Computational Component)를 개발자가 식별하는 데 도움이 된다.

파이토치에서 사용하는 cuDNN 백엔드(Backend)는 추가적인 구성 고려사항(Configuration Consideration)을 제공한다. torch.backends.cudnn.deterministic을 True로 설정하면 cuDNN 합성곱 연산이 결정론적 알고리즘으로 제한되며, torch.backends.cudnn.benchmark를 False로 설정하면 실행 시간 벤치마킹(Runtime Benchmarking)에 기반한 알고리즘 선택이 비활성화된다. 이러한 설정은 서로 다른 변동성의 원천을 제어하므로 결정론적 실행을 보장하기 위한 상호 대체 가능한 메커니즘으로 취급해서는 안 된다.

CUDA 기반 워크플로우에서는 특정 연산의 결정론적 동작을 구현하기 위해 별도의 환경 변수(Environment Variable)가 필요할 수 있다. 예를 들어 CUDA 및 파이토치 환경에서 필요한 경우 CUBLAS_WORKSPACE_CONFIG를 :4096:8 또는 :16:8과 같은 지원되는 값으로 구성할 수 있다. 이러한 설정은 CUDA 초기화(CUDA Initialization) 이전에 적용되어야 하며, 프레임워크 버전(Framework Version) 및 가속기 구성(Accelerator Configuration)과 함께 문서화되어야 한다.

잭스(JAX)는 함수형 프로그래밍(Functional Programming), 명시적인 난수 키 관리(Explicit Random Key Management), 컴파일러 기반 실행(Compiler-based Execution)을 통해 재현성에 접근한다. 잭스의 난수 연산은 일반적으로 동일한 키와 입력에서 일관된 결과를 생성하도록 설계되어 있다. 그러나 결정론적 난수 생성(Deterministic Random Number Generation)이 모든 컴파일된 수치 연산(Compiled Numerical Operation)의 결정론적 실행을 의미하지는 않는다. 가속기 커널(Accelerator Kernel), 컴파일러 변환(Compiler Transformation), 병렬 축약 연산(Parallel Reduction)은 여전히 계산 결과에 영향을 미칠 수 있다.

잭스에서 사용하는 XLA 컴파일러(XLA Compiler)는 연산 융합(Operation Fusion), 메모리 최적화(Memory Optimization), 장치별 커널 선택(Device-specific Kernel Selection)을 포함하여 계산 그래프(Computation Graph)에 대한 광범위한 최적화를 수행한다. 컴파일러 버전(Compiler Version), 실행 백엔드(Execution Backend), 최적화 구성(Optimization Configuration)의 변경은 수치적 동작(Numerical Behavior)에 영향을 미칠 수 있다. 따라서 재현 가능한 잭스 워크플로우는 일관된 컴파일러 설정, 장치 구성(Device Configuration), 수치 정밀도 정책(Numerical Precision Policy), 난수 키 파생 전략(Random Key Derivation Strategy)을 유지해야 한다.

결정론적 데이터 로딩(Deterministic Data Loading)은 재현 가능한 학습의 또 다른 핵심 구성 요소이다. 데이터셋 열거(Dataset Enumeration), 파일 탐색(File Discovery), 샘플 셔플링(Sample Shuffling), 배치 구성(Batching), 전처리(Preprocessing)는 일관된 규칙을 따라야 한다. 파일 시스템 열거(File System Enumeration)는 항상 안정적인 순서를 보장하지 않으므로 데이터셋 매니페스트(Dataset Manifest) 또는 명시적으로 정렬된 파일 목록(Sorted File List)을 사용해야 한다. 안정적인 샘플 식별자는 결정론적 변환(Deterministic Transformation)을 개별 학습 샘플과 연결하는 데에도 도움이 된다.

병렬 데이터 로딩(Parallel Data Loading)은 작업자 프로세스(Worker Process)와 해당 난수 생성기(Random Number Generator)에 대한 신중한 조정을 요구한다. 각 작업자는 재현 가능하게 파생된 시드를 할당받아야 하며, 샘플링 메커니즘(Sampling Mechanism)은 일관된 배치 순서(Batch Ordering)를 유지해야 한다. 작업자 수(Worker Count), 사전 가져오기 동작(Prefetching Behavior), 스케줄링(Scheduling)의 변경은 변경 가능한 난수 상태(Mutable Random State)에 의존하는 파이프라인에 영향을 미칠 수 있다. 샘플 기반 무작위성(Sample-based Randomness)은 이러한 실행 차이에 대한 민감도를 감소시킬 수 있다.

분산 학습(Distributed Training)은 기울기 동기화(Gradient Synchronization)와 매개변수 갱신이 여러 장치 또는 컴퓨팅 노드(Computing Node) 사이의 통신에 의존하기 때문에 추가적인 문제를 발생시킨다. 올리듀스(All-reduce)와 같은 집합 통신 연산(Collective Operation)은 서로 다른 프로세스의 수치 값을 결합한다. 개별 계산이 결정론적으로 수행되더라도 통신 알고리즘(Communication Algorithm), 축약 연산 순서(Reduction Ordering), 장치 토폴로지(Device Topology), 프로세스 수(Process Count)의 변경은 부동소수점 누적 결과(Floating-point Accumulation Result)를 변화시킬 수 있다.

결정론적 분산 학습(Deterministic Distributed Training)을 유지하려면 일관된 하드웨어 구성(Hardware Configuration), 프로세스 할당(Process Assignment), 통신 라이브러리(Communication Library), 데이터 분할 정책(Data Partitioning Policy)이 필요하다. 모델 복제본(Model Replica)은 동일한 매개변수에서 시작해야 하며, 분산 샘플러(Distributed Sampler)는 조정된 셔플링 규칙(Shuffling Rule)을 사용해야 한다. 의도하지 않은 상관관계(Unintended Correlation)를 방지하고 동등한 학습 구성에서 재현 가능한 확률적 동작을 보장하기 위해 프로세스별 난수 스트림(Process-specific Random Stream)도 일관되게 파생되어야 한다.

수치 정밀도 설정(Numerical Precision Settings)은 재현성에 상당한 영향을 미친다. 혼합 정밀도 학습(Mixed Precision Training)은 계산 효율성을 향상시키고 메모리 사용량(Memory Consumption)을 감소시키기 위해 FP32, FP16, BF16과 같은 수치 형식(Numerical Format)을 결합한다. 정밀도 정책(Precision Policy)의 변경은 반올림 동작(Rounding Behavior), 기울기 계산, 매개변수 갱신을 변화시킬 수 있다. 따라서 재현 가능한 실험은 일관된 자동 혼합 정밀도(Automatic Mixed Precision, AMP) 설정과 손실 스케일링 구성(Loss Scaling Configuration)을 유지해야 한다.

텐서플로트-32(TensorFloat-32, TF32)와 같은 하드웨어 전용 가속 기능(Hardware-specific Acceleration Feature) 역시 수치 결과에 영향을 미칠 수 있다. 이러한 기능은 행렬 곱셈과 합성곱 연산의 성능을 크게 향상시킬 수 있지만, 기존 FP32 계산과 비교하여 서로 다른 수치 결과를 생성할 수 있다. 정밀도 관련 설정(Precision-related Settings)은 명시적으로 기록되어야 하며, 호환 가능한 하드웨어 환경에서 학습 실행 결과를 비교할 때 동등한 구성이 유지되어야 한다.

체크포인팅(Checkpointing)은 결정론적 학습을 재개하는 데 필요한 계산 상태(Computational State)를 보존해야 한다. 최적화기 상태(Optimizer State), 학습률 스케줄러 상태(Learning Rate Scheduler State), 난수 생성기 상태(Random Generator State), 데이터 샘플링 위치(Data Sampling Position)가 후속 갱신에 영향을 미치므로 모델 매개변수만 저장하는 것은 충분하지 않다. 혼합 정밀도 워크플로우에서는 기울기 스케일러 상태(Gradient Scaler State)의 보존도 필요할 수 있다. 분산 체크포인트(Distributed Checkpoint)는 필요한 경우 관련 프로세스별 정보(Process-specific Information)를 유지해야 한다.

결정론적 실행은 상당한 성능 상충관계(Performance Trade-off)를 발생시킬 수 있다. 일관된 연산 순서를 강제하는 알고리즘은 추가적인 동기화(Synchronization), 메모리 할당(Memory Allocation), 계산 자원(Computational Resource)을 필요로 할 수 있다. 엄격한 결정론(Strict Determinism)이 활성화되면 일부 고도로 최적화된 가속기 커널을 사용할 수 없게 될 수 있다. 따라서 학습 처리량(Training Throughput), GPU 활용률(GPU Utilization), 전체 실행 시간(Overall Execution Time)은 성능 중심 구성(Performance-oriented Configuration)에서 관찰되는 결과와 달라질 수 있다.

적절한 결정론 수준(Level of Determinism)은 AI 프로젝트의 목표에 따라 달라진다. 디버깅(Debugging), 회귀 테스트(Regression Testing), 과학적 검증(Scientific Validation), 통제된 모델 비교(Controlled Model Comparison)는 엄격한 결정론적 설정을 통해 이점을 얻을 수 있다. 반면 대규모 운영 학습(Large-scale Production Training)은 통계적 재현성(Statistical Reproducibility)을 유지하면서 계산 효율성을 우선시할 수 있다. 동등한 성능 분포(Performance Distribution)가 반드시 동일한 모델 매개변수를 의미하지는 않으므로 이러한 접근 방식은 명확하게 구분되어야 한다.

결정론적 동작은 구성 설정만으로 가정해서는 안 되며, 반복적인 실험 실행(Repeated Experimental Execution)을 통해 검증되어야 한다. 개발자는 초기 매개변수 값(Initial Parameter Value), 샘플 순서(Sample Ordering), 중간 손실값(Intermediate Loss), 기울기 값(Gradient Value), 최종 모델 매개변수(Final Model Parameter), 평가 지표(Evaluation Metric)를 비교할 수 있다. 최초의 불일치 지점(Point of Divergence)을 식별하면 예상하지 못한 변동성이 데이터 처리(Data Processing), 모델 계산(Model Computation), 최적화(Optimization), 분산 통신(Distributed Communication) 중 어디에서 발생하는지 파악하는 데 도움이 된다.

비트 단위 재현성(Bitwise Reproducibility)은 가장 엄격한 형태의 결정론적 실행으로, 계산 결과의 이진 표현(Binary Representation)이 완전히 동일해야 한다. 수치적 재현성(Numerical Reproducibility)은 사전에 정의된 허용 오차(Predefined Tolerance) 범위 내의 차이를 허용하며, 통계적 재현성(Statistical Reproducibility)은 반복적인 실험에서 일관된 성능 분포를 확보하는 데 중점을 둔다. 적절한 재현성 기준(Reproducibility Criterion)을 선택하면 프레임워크 기반 학습 워크플로우(Framework-based Training Workflow)에 대한 현실적인 기대 수준을 설정할 수 있다.

실험 추적 시스템(Experiment Tracking System)은 난수 시드, 프레임워크 버전, 하드웨어 사양(Hardware Specification), 드라이버 버전(Driver Version), 수치 정밀도 정책, 데이터셋 식별자(Dataset Identifier)와 함께 결정론적 실행 설정을 기록해야 한다. 이러한 설정은 구성 파일(Configuration File)에 유지하고 개별 실험 기록(Experiment Record)과 연결할 수 있다. 명시적인 문서화(Explicit Documentation)를 통해 개발 조직은 실행 조건을 재구성하고 과거 학습 결과 사이에서 발생하는 불일치(Discrepancy)를 조사할 수 있다.

결정론적 설정만으로 서로 다른 운영체제(Operating System), 가속기 아키텍처(Accelerator Architecture), 프레임워크 릴리스(Framework Release), 컴파일러 버전에서 동일한 결과를 보장할 수는 없다. 따라서 재현성은 명확하게 정의된 실행 환경(Execution Environment) 내에서 평가되어야 한다. 환경 고정(Environment Locking), 데이터 버전 관리(Data Versioning), 코드 버전 관리(Code Versioning), 구성 기반 학습(Config-driven Training)은 실험 변동성(Experimental Variability)의 추가적인 원천을 제어함으로써 결정론적 실행을 보완한다.

견고한 프레임워크 기반 학습 워크플로우(Robust Framework-based Training Workflow)는 결정론적 실행을 독립적인 프레임워크 옵션(Framework Option)이 아니라 구성 가능한 엔지니어링 역량(Configurable Engineering Capability)으로 취급한다. 텐서플로, 파이토치, 잭스는 계산 동작을 제어하기 위한 서로 다른 메커니즘을 제공하며, 각각 고유한 한계를 가진다. 이러한 메커니즘을 체계적인 검증(Systematic Validation), 체크포인팅, 실험 추적(Experiment Tracking), 환경 관리(Environment Management)와 통합함으로써 신뢰할 수 있고 투명하며 감사 가능한 AI 학습 파이프라인(Auditable AI Training Pipeline)을 구축할 수 있다.

## 08.03 Environment Lock Conda Pip Docker [w/Code]

![](images/image4.png){width="7.268055555555556in" height="7.268055555555556in"}

환경 고정(Environment Locking)은 인공지능(Artificial Intelligence, AI) 및 기계학습(Machine Learning, ML) 워크플로우에서 재현성(Reproducibility)을 유지하기 위한 기본적인 엔지니어링 기법이다. 소스 코드(Source Code), 데이터셋(Dataset), 모델 구성(Model Configuration), 난수 시드(Random Seed)가 변경되지 않더라도 소프트웨어 환경(Software Environment)의 차이로 인해 일관되지 않은 결과가 생성될 수 있다. 환경 고정은 실험을 재현하는 데 필요한 의존성(Dependency)과 실행 조건(Execution Condition)을 명시적으로 정의하고 보존함으로써 이러한 문제를 해결한다.

AI 실행 환경(AI Execution Environment)은 운영체제(Operating System), 프로그래밍 언어 런타임(Programming Language Runtime), 수치 계산 라이브러리(Numerical Computing Library), 딥러닝 프레임워크(Deep Learning Framework), 하드웨어 가속 라이브러리(Hardware Acceleration Library), 애플리케이션별 의존성(Application-specific Dependency)을 포함하는 여러 상호 연결된 소프트웨어 계층(Software Layer)으로 구성된다. 이러한 계층 중 하나라도 변경되면 계산 동작(Computational Behavior), 수치 정밀도(Numerical Precision), 호환성(Compatibility), 성능(Performance)에 영향을 미칠 수 있다. 따라서 재현성을 확보하려면 전체 소프트웨어 의존성 구조(Software Dependency Structure)를 체계적으로 관리해야 한다.

AI 프로젝트에 복잡한 프레임워크와 외부 라이브러리(External Library)가 통합됨에 따라 의존성 관리(Dependency Management)의 중요성이 더욱 증가한다. 텐서플로(TensorFlow), 파이토치(PyTorch), 잭스(JAX)는 독립적으로 발전하는 수많은 지원 패키지(Supporting Package)에 의존한다. 호환성 검증(Compatibility Verification) 없이 최신 패키지 버전(Package Version)을 설치하면 예상하지 못한 동작이나 실행 실패(Execution Failure)가 발생할 수 있다. 환경 고정은 통제 가능하고 식별 가능한 소프트웨어 구성 요소(Software Component)의 조합을 확립함으로써 이러한 불확실성(Uncertainty)을 감소시킨다.

버전 고정(Version Pinning)은 환경 고정을 위한 가장 기본적인 메커니즘 중 하나이다. 패키지 관리자(Package Manager)가 호환 가능한 임의의 버전을 설치하도록 허용하는 대신 개발자가 필요한 패키지 버전을 명시적으로 지정한다. 그러나 직접 의존성(Direct Dependency)만 고정하면 전이 의존성(Transitive Dependency)이 완전히 고정되지 않을 수 있다. 포괄적인 환경 고정 전략(Environment Locking Strategy)은 전체 의존성 그래프(Dependency Graph)를 파악하고 모든 관련 패키지의 버전을 보존해야 한다.

콘다(Conda)는 과학 계산(Scientific Computing)과 AI 개발에서 널리 사용되는 환경 및 패키지 관리 시스템(Environment and Package Management System)이다. 파이썬(Python)에만 집중하는 패키지 관리자와 달리 콘다는 프로그래밍 언어 런타임, 컴파일된 수치 계산 라이브러리(Compiled Numerical Library), 다양한 네이티브 의존성(Native Dependency)을 관리할 수 있다. 이러한 기능은 복잡한 소프트웨어 호환성 관계(Software Compatibility Relationship)를 요구하는 기계학습 프레임워크(Machine Learning Framework)의 격리된 환경(Isolated Environment)을 구축하는 데 특히 유용하다.

콘다 환경(Conda Environment)은 서로 호환되지 않는 의존성을 공유하지 않으면서 여러 AI 프로젝트가 동일한 컴퓨팅 시스템(Computing System)에서 공존할 수 있도록 한다. 각 환경은 독립적인 파이썬 버전(Python Version), 수치 계산 라이브러리, 프레임워크 설치 구성(Framework Installation)을 유지할 수 있다. 따라서 개발자는 시스템 전체의 파이썬 설치(System-wide Python Installation)를 변경하거나 관련 없는 프로젝트의 실행 환경을 방해하지 않으면서 서로 다른 텐서플로, 파이토치 또는 잭스 구성을 실험할 수 있다.

environment.yml 파일은 콘다 환경을 기술하기 위한 구조화된 메커니즘(Structured Mechanism)을 제공한다. 이 파일에는 환경 이름(Environment Name), 패키지 채널(Package Channel), 파이썬 버전, 필수 의존성(Required Dependency), pip를 통해 설치되는 패키지를 지정할 수 있다. 이러한 파일을 버전 관리 저장소(Version-controlled Repository)에 저장하면 개발 조직이 환경 요구사항(Environment Requirement)을 공유하고 서로 다른 컴퓨팅 시스템에서 유사한 소프트웨어 구성(Software Configuration)을 재구성할 수 있다.

기존 콘다 환경을 내보내는 작업(Environment Export)은 설치된 의존성을 보존하기 위한 실용적인 방법을 제공한다. conda env export 명령은 패키지 정보를 YAML 형식(YAML Representation)으로 기록하며, 명시적 패키지 명세(Explicit Package Specification)는 더욱 상세한 플랫폼별 설치 정보(Platform-specific Installation Information)를 기록할 수 있다. 그러나 내보낸 환경에는 운영체제 의존성(Operating System Dependency), 빌드 식별자(Build Identifier), 로컬 경로(Local Path)가 포함될 수 있으며, 이는 서로 다른 플랫폼 간의 이식성(Portability)을 저하시킬 수 있다.

콘다락(Conda-lock)은 환경 명세(Environment Specification)를 플랫폼별 패키지 버전(Platform-specific Package Version)과 아티팩트 참조(Artifact Reference)로 해석함으로써 더욱 포괄적인 의존성 고정(Dependency Locking) 방식을 제공한다. 지원되는 운영체제와 아키텍처(Architecture)에 대한 잠금 파일(Lock File)을 생성할 수 있으므로 의존성 해결(Dependency Resolution)을 반복적으로 수행하지 않고도 환경을 재구성할 수 있다. 이러한 접근 방식은 서로 다른 플랫폼에서 서로 다른 패키지 빌드(Package Build)가 필요할 수 있다는 점을 고려하면서 환경의 일관성(Consistency)을 향상시킨다.

pip는 표준 파이썬 패키지 설치 도구(Python Package Installer)이며 많은 프레임워크 기반 AI 워크플로우의 핵심 구성 요소로 사용된다. pip는 파이썬 패키지 인덱스(Python Package Index, PyPI) 및 기타 저장소(Repository)를 통해 배포되는 파이썬 패키지에 접근할 수 있도록 한다. 일반적으로 pip는 venv를 사용하여 생성된 격리된 가상 환경(Isolated Virtual Environment)과 함께 사용되며, 개발자가 전역 파이썬 패키지 설치(Global Python Package Installation)를 변경하지 않고 프로젝트별 의존성(Project-specific Dependency)을 유지할 수 있도록 한다.

requirements.txt 파일은 파이썬 의존성(Python Dependency)을 기록하기 위한 일반적인 메커니즘이다. 정확한 버전 명세(Exact Version Specification)를 사용하면 설치 과정에서 예상하지 못한 패키지 업그레이드(Package Upgrade)를 방지할 수 있다. pip freeze 명령은 설치된 파이썬 패키지의 버전을 기록하고 환경 재구성(Environment Reconstruction)을 위한 편리한 출발점을 제공한다. 그러나 운영체제, 파이썬 런타임 또는 외부 시스템 수준 의존성(External System-level Dependency)까지 기록하지는 않는다.

더욱 발전된 pip 기반 워크플로우(pip-based Workflow)는 의존성 선언(Dependency Declaration)과 해결된 의존성 잠금(Resolved Dependency Lock)을 구분한다. pip-tools와 같은 도구는 상위 수준의 요구사항(High-level Requirement)을 모든 버전이 고정된 의존성 명세(Fully Pinned Dependency Specification)로 변환할 수 있다. 다운로드된 아티팩트(Downloaded Artifact)를 검증하기 위해 패키지 해시(Package Hash)를 포함할 수도 있다. 이러한 메커니즘은 설치 무결성(Installation Integrity)을 향상시키고 동일한 의존성 선언으로부터 서로 다른 환경이 구성될 가능성을 감소시킨다.

파이썬 패키지 호환성(Python Package Compatibility)은 패키지 버전 번호(Package Version Number) 이상의 요소에 의존한다. 바이너리 휠(Binary Wheel)은 특정 파이썬 버전, 운영체제, 프로세서 아키텍처(Processor Architecture), 하드웨어 가속 구성(Hardware Acceleration Configuration)을 대상으로 제작될 수 있다. 특정 플랫폼에서 정상적으로 설치되는 패키지 버전이라도 다른 플랫폼에서는 별도의 바이너리 배포본(Binary Distribution)이 필요할 수 있다. 따라서 환경 고정은 패키지 출처(Package Source), 플랫폼 정보(Platform Information), 관련 설치 매개변수(Installation Parameter)를 보존해야 한다.

선호하는 콘다 채널(Conda Channel)에서 특정 의존성을 사용할 수 없는 경우 콘다와 pip를 결합하여 사용할 수 있다. 그러나 두 패키지 관리자는 독립적으로 의존성을 해결할 수 있으므로 패키지 관리자를 혼합하여 사용하는 경우 신중한 조정(Coordination)이 필요하다. 실용적인 접근 방식은 콘다에서 관리하는 의존성(Conda-managed Dependency)을 먼저 설치한 후 나머지 파이썬 패키지를 pip를 통해 설치하는 것이다. 이후의 변경 사항은 일관되지 않은 패키지 상태(Inconsistent Package State)가 발생하지 않도록 통제되어야 한다.

도커(Docker)는 애플리케이션 의존성(Application Dependency)과 운영체제 사용자 공간 구성 요소(Operating System User-space Component)를 컨테이너 이미지(Container Image) 내부에 캡슐화(Encapsulation)함으로써 환경 고정의 범위를 개별 패키지 관리 이상으로 확장한다. 컨테이너 이미지에는 파이썬 런타임, AI 프레임워크, 수치 계산 라이브러리, 애플리케이션 코드(Application Code), 시스템 유틸리티(System Utility)가 포함될 수 있다. 이러한 패키징 방식(Packaging Approach)은 개발 워크스테이션(Development Workstation), 학습 서버(Training Server), 배포 인프라(Deployment Infrastructure) 전반에서 더욱 일관된 실행을 가능하게 한다.

도커파일(Dockerfile)은 컨테이너 이미지를 구축하는 데 필요한 명령(Instruction)을 정의한다. 일반적으로 기본 이미지(Base Image), 시스템 패키지 설치(System Package Installation), 파이썬 의존성 설치(Python Dependency Installation), 애플리케이션 파일(Application File), 환경 변수(Environment Variable), 실행 명령(Execution Command)을 지정한다. 도커파일을 버전 관리(Version Control) 시스템에서 유지하면 개발자는 환경 변경 사항을 검토하고 자동화되고 투명한 빌드 프로세스(Build Process)를 통해 컨테이너 이미지를 재구성할 수 있다.

도커 이미지 태그(Docker Image Tag)만으로는 불변 환경(Immutable Environment)을 보장할 수 없다. 레지스트리 관리자(Registry Maintainer)가 특정 태그와 연결된 이미지를 갱신할 수 있기 때문이다. 암호학적 다이제스트(Cryptographic Digest)를 통해 기본 이미지를 참조하면 이미지 식별성(Image Identity)을 더욱 엄격하게 제어할 수 있다. 마찬가지로 이미지 구축 과정에서 설치되는 시스템 패키지와 파이썬 의존성도 버전을 고정하거나 통제된 저장소(Controlled Repository)에서 확보하여 빌드 시점의 변동성(Build-time Variability)을 감소시켜야 한다.

GPU 지원 도커 환경(GPU-enabled Docker Environment)은 컨테이너화된 소프트웨어(Containerized Software)와 호스트 수준 하드웨어 드라이버(Host-level Hardware Driver) 사이의 조정을 필요로 한다. 예를 들어 NVIDIA 컨테이너 툴킷(NVIDIA Container Toolkit)은 지원되는 컨테이너가 호스트 드라이버 인프라(Host Driver Infrastructure)를 통해 NVIDIA GPU에 접근할 수 있도록 한다. CUDA 사용자 공간 라이브러리(CUDA User-space Library)는 컨테이너 내부에 패키징할 수 있지만, 호스트 드라이버(Host Driver)와 물리적 가속기(Physical Accelerator)는 여전히 호환성 요구사항(Compatibility Requirement)을 충족해야 하는 외부 의존성(External Dependency)으로 남는다.

텐서플로, 파이토치, 잭스 환경은 가속기 관련 의존성(Accelerator-related Dependency)을 명시적으로 문서화해야 한다. CUDA 런타임 버전(CUDA Runtime Version), cuDNN 라이브러리, NCCL과 같은 통신 라이브러리(Communication Library), 프레임워크별 바이너리 빌드(Framework-specific Binary Build)는 실행 호환성(Execution Compatibility)과 수치적 동작(Numerical Behavior)에 영향을 미칠 수 있다. 컨테이너화(Containerization)는 이러한 구성 요소의 배포를 단순화하지만 기반 하드웨어(Underlying Hardware) 및 드라이버와의 호환성을 검증해야 할 필요성까지 제거하지는 않는다.

컨테이너 기반 실행(Containerized Execution)은 체계적으로 관리되어야 하는 추가적인 구성 변수(Configuration Variable)도 도입한다. CPU 및 메모리 제한(Memory Limit), GPU 가시성(GPU Visibility), 공유 메모리 할당(Shared Memory Allocation), 마운트된 스토리지 볼륨(Mounted Storage Volume), 환경 변수는 학습 동작(Training Behavior)과 성능에 영향을 미칠 수 있다. 재현 가능한 컨테이너 워크플로우(Reproducible Container Workflow)는 컨테이너 이미지 정의(Container Image Definition)에만 의존하지 않고 관련 런타임 인수(Runtime Argument)와 오케스트레이션 구성(Orchestration Configuration)을 보존해야 한다.

환경 고정은 실험 추적(Experiment Tracking) 및 모델 생애주기 관리(Model Lifecycle Management)와 통합되어야 한다. 각 학습 실행(Training Run)은 환경 명세, 의존성 잠금 파일(Dependency Lock File), 프레임워크 버전(Framework Version), 컨테이너 이미지 다이제스트(Container Image Digest), 관련 하드웨어 정보(Hardware Information)를 기록해야 한다. 이러한 정보를 실험 식별자(Experiment Identifier) 및 모델 체크포인트(Model Checkpoint)와 연결하면 개발 조직이 과거 학습 조건(Historical Training Condition)을 재구성하고 성능 불일치(Performance Discrepancy)를 조사할 수 있다.

자동화된 환경 검증(Automated Environment Validation)은 의존성 고정을 보완하는 중요한 절차이다. 새롭게 구축된 환경은 설치 검사(Installation Check), 패키지 임포트 테스트(Package Import Test), 가속기 가용성 검사(Accelerator Availability Check), 소규모 학습 실험(Small-scale Training Experiment)을 거쳐야 한다. 스모크 테스트(Smoke Test)는 계산 비용이 높은 학습을 시작하기 전에 누락된 의존성(Missing Dependency), 호환되지 않는 바이너리 패키지(Incompatible Binary Package), 하드웨어 구성 문제(Hardware Configuration Issue)를 식별할 수 있다. 검증 결과(Validation Result)는 환경 메타데이터(Environment Metadata)와 함께 보존되어야 한다.

장기 재현성(Long-term Reproducibility)은 소프트웨어 아티팩트(Software Artifact)의 지속적인 가용성(Continued Availability)에도 의존한다. 패키지 저장소(Package Repository)에서 배포본이 제거되거나 컨테이너 레지스트리(Container Registry)에서 이미지가 삭제될 수 있으며, 외부 다운로드 위치(External Download Location)에 접근할 수 없게 될 수도 있다. 조직은 통제된 패키지 저장소, 보관된 잠금 파일(Archived Lock File), 보존된 컨테이너 이미지(Retained Container Image)를 유지하는 방안을 고려해야 한다. 보안 업데이트(Security Update)는 통제되지 않은 변경이 아니라 버전이 관리되는 환경 개정(Versioned Environment Revision)을 통해 적용되어야 한다.

실용적인 환경 고정 전략(Practical Environment Locking Strategy)은 프로젝트 요구사항(Project Requirement)에 따라 콘다, pip, 도커를 결합한다. 콘다는 격리된 환경과 네이티브 의존성 관리(Native Dependency Management)를 지원하며, pip는 파이썬 패키지 및 의존성 고정 도구(Dependency Locking Tool)에 대한 접근을 제공하고, 도커는 더욱 광범위한 실행 환경을 캡슐화한다. 이러한 기술을 결정론적 학습(Deterministic Training), 데이터 버전 관리(Data Versioning), 코드 버전 관리(Code Versioning), 구성 기반 워크플로우(Config-driven Workflow)와 통합하면 재현 가능하고 감사 가능한 AI 개발(Reproducible and Auditable AI Development)을 위한 신뢰성 높은 기반을 구축할 수 있다.

## 08.04 Data Versioning

![](images/image5.png){width="7.268055555555556in" height="7.268055555555556in"}

데이터 버전 관리(Data Versioning)는 인공지능(Artificial Intelligence, AI) 및 기계학습(Machine Learning, ML) 워크플로우에서 재현성(Reproducibility)을 유지하기 위한 기본적인 엔지니어링 기법이다. 모델 성능(Model Performance)은 아키텍처(Architecture), 최적화 알고리즘(Optimization Algorithm), 학습 구성(Training Configuration)뿐만 아니라 개발 과정에서 사용된 정확한 데이터에도 의존한다. 데이터 버전 관리는 개별 실험과 관련된 데이터셋을 식별(Identification), 보존(Preservation), 재구성(Reconstruction)하기 위한 체계적인 메커니즘을 확립한다.

전통적인 소프트웨어 애플리케이션(Traditional Software Application)과 달리 AI 시스템은 동작 특성의 상당 부분을 학습 데이터(Training Data)로부터 획득한다. 샘플 구성(Sample Composition), 어노테이션 품질(Annotation Quality), 클래스 분포(Class Distribution), 전처리 절차(Preprocessing Procedure)의 변경은 모델 성능에 상당한 영향을 미칠 수 있다. 소스 코드(Source Code)와 하이퍼파라미터(Hyperparameter)가 변경되지 않더라도 기반 데이터셋(Underlying Dataset)의 수정으로 인해 서로 다른 결과가 생성될 수 있다. 따라서 데이터셋 버전(Dataset Version)은 필수적인 실험 의존성(Experimental Dependency)으로 취급되어야 한다.

데이터셋 버전(Dataset Version)은 데이터 집합과 관련 메타데이터(Metadata)의 식별 가능한 상태(Identifiable State)를 나타낸다. 여기에는 원시 샘플(Raw Sample), 어노테이션(Annotation), 디렉터리 구조(Directory Structure), 전처리 명세(Preprocessing Specification), 데이터셋 분할 정보(Dataset Partition Information)가 포함될 수 있다. 각 버전에는 이전 또는 이후 상태와 구분하고 해당 학습 환경(Training Environment)을 재구성할 수 있도록 고유 식별자(Unique Identifier)가 연결되어야 한다.

원시 데이터(Raw Data)는 일반적으로 후속 처리를 위한 불변의 기반(Immutable Foundation)으로 보존되어야 한다. 원본 파일(Original File)을 직접 덮어쓰면 전처리 오류(Preprocessing Error), 어노테이션 변경(Annotation Change), 예상하지 못한 모델 동작(Model Behavior)을 조사하기 어려워진다. 대신 정제된 데이터셋(Cleaned Dataset), 변환된 데이터셋(Transformed Dataset), 증강된 데이터셋(Augmented Dataset)은 파생 아티팩트(Derived Artifact)로 관리되어야 한다. 이러한 분리는 원본 관측 데이터(Original Observation)와 처리된 학습 입력(Processed Training Input) 사이의 추적 가능한 관계(Traceable Relationship)를 확립한다.

데이터셋 버전 관리는 데이터 내용(Data Content)과 구조적 정보(Structural Information)를 모두 기록해야 한다. 컴퓨터 비전(Computer Vision) 애플리케이션에서는 이미지 파일(Image File), 어노테이션 형식(Annotation Format), 클래스 정의(Class Definition), 경계 상자(Bounding Box), 분할 마스크(Segmentation Mask), 디렉터리 구성(Directory Organization)이 포함된다. 자연어 처리(Natural Language Processing, NLP) 애플리케이션에서는 모델 입력에 영향을 미치는 텍스트 문서(Text Document), 토큰화 구성(Tokenization Configuration), 어휘 정의(Vocabulary Definition), 레이블링 규칙(Labeling Rule)이 포함될 수 있다.

정형 데이터셋(Tabular Dataset)과 시계열 데이터셋(Time-series Dataset)은 스키마(Schema), 특성 정의(Feature Definition), 샘플링 간격(Sampling Interval), 결측값 처리(Missing-value Handling)의 변경이 실험 결과에 영향을 미칠 수 있으므로 추가적인 버전 관리 요구사항(Versioning Requirement)을 가진다. 데이터셋 버전은 열 이름(Column Name), 데이터 유형(Data Type), 측정 단위(Measurement Unit), 시간적 경계(Temporal Boundary), 특성 변환 명세(Feature Transformation Specification)를 보존해야 한다. 이러한 세부 정보는 과거 학습 입력의 일관된 해석과 재구성을 지원한다.

데이터셋 매니페스트(Dataset Manifest)는 데이터셋 버전의 내용과 구조를 기록하기 위한 실용적인 메커니즘을 제공한다. 매니페스트에는 샘플 식별자(Sample Identifier), 파일 경로(File Path), 체크섬(Checksum), 어노테이션 참조(Annotation Reference), 클래스 레이블(Class Label), 분할 할당 정보(Partition Assignment)가 포함될 수 있다. CSV, JSON 또는 YAML 형식으로 기계 판독 가능한 매니페스트(Machine-readable Manifest)를 유지하면 자동화된 검증(Automated Validation)이 가능해지며 데이터셋 구성을 재구성하기 위한 안정적인 참조 정보(Stable Reference)를 제공할 수 있다.

암호학적 해싱(Cryptographic Hashing)은 데이터셋 무결성(Dataset Integrity)을 검증하고 내용 변경(Content Change)을 식별하기 위해 일반적으로 사용된다. SHA-256과 같은 해시 함수(Hash Function)는 파일 내용으로부터 디지털 지문(Digital Fingerprint)을 생성한다. 파일이 수정되면 일반적으로 해시값(Hash Value)도 변경되므로 자동화 시스템(Automated System)이 불일치(Discrepancy)를 탐지할 수 있다. 데이터셋 수준 식별자(Dataset-level Identifier)는 개별 파일 해시(File Hash)와 메타데이터를 포함하는 일관된 순서의 매니페스트로부터 파생될 수도 있다.

데이터셋 분할 버전 관리(Dataset Partition Versioning)는 신뢰할 수 있는 모델 평가(Model Evaluation)를 위해 특히 중요하다. 학습 데이터셋(Training Dataset), 검증 데이터셋(Validation Dataset), 테스트 데이터셋(Test Dataset)은 통제되지 않은 무작위 샘플링(Random Sampling)을 통해 재구성되는 대신 명시적인 샘플 할당(Explicit Sample Assignment)과 연결되어야 한다. 고정된 난수 시드(Fixed Random Seed)는 재현 가능한 데이터셋 분할 생성을 지원하지만, 생성된 분할 매니페스트(Partition Manifest)를 보존하면 데이터셋 순서(Dataset Ordering)와 샘플링 구현(Sampling Implementation)의 변경으로부터 더욱 강력한 보호를 제공할 수 있다.

데이터 누출 방지(Data Leakage Prevention)는 데이터셋 버전 관리와 통합되어야 한다. 서로 관련된 샘플(Related Sample), 중복 레코드(Duplicate Record), 시간적 관측 데이터(Temporal Observation), 동일한 데이터 취득 세션(Data Acquisition Session)에서 생성된 이미지는 서로 조정된 분할 할당(Coordinated Partition Assignment)이 필요할 수 있다. 버전이 관리되는 분할 정의(Versioned Partition Definition)는 이러한 관계가 여러 실험에서 일관되게 유지되도록 하며, 후속 개발 과정에서 검증 데이터셋 또는 테스트 데이터셋이 의도하지 않게 오염되는 현상(Dataset Contamination)을 방지한다.

어노테이션 버전 관리(Annotation Versioning)는 지도학습 워크플로우(Supervised Learning Workflow)의 또 다른 핵심 요구사항이다. 도메인 지식(Domain Knowledge)이 향상됨에 따라 레이블(Label)이 수정되거나 확장되거나 재분류될 수 있다. 어노테이션 지침(Annotation Guideline)의 변경 역시 기존 샘플의 해석에 영향을 미칠 수 있다. 어노테이션 버전을 독립적으로 보존하거나 데이터셋 버전과 명시적으로 연결하면 개발자는 레이블링 변경(Labeling Change)이 모델 동작에 어떠한 영향을 미치는지 식별할 수 있다.

데이터 전처리 파이프라인(Data Preprocessing Pipeline)은 해당 파이프라인에서 생성된 데이터셋과 함께 버전 관리되어야 한다. 크기 조정(Resizing), 정규화(Normalization), 필터링(Filtering), 토큰화(Tokenization), 특성 추출(Feature Extraction), 결측값 대체(Missing-value Imputation)와 같은 연산은 모델 입력(Model Input)을 상당히 변화시킬 수 있다. 재현성을 확보하려면 각 처리된 데이터셋 아티팩트(Processed Dataset Artifact)를 생성하는 데 사용된 전처리 코드(Preprocessing Code), 구성 매개변수(Configuration Parameter), 의존성 버전(Dependency Version), 입력 데이터셋 식별자(Input Dataset Identifier)를 보존해야 한다.

데이터 증강(Data Augmentation)은 증강된 샘플이 학습 이전에 생성되거나 실행 과정에서 동적으로 생성될 수 있으므로 추가적인 고려사항을 도입한다. 오프라인 데이터 증강(Offline Data Augmentation)은 실제 데이터로 저장되어 직접 버전 관리할 수 있는 데이터셋 아티팩트를 생성한다. 온라인 데이터 증강(Online Data Augmentation)은 생성된 모든 샘플을 저장하는 대신 변환 구성(Transformation Configuration), 구현 버전(Implementation Version), 난수 시드 정책(Random Seed Policy), 관련 실행 설정(Execution Setting)을 보존해야 한다.

깃(Git)은 소스 코드, 구성 파일(Configuration File), 비교적 작은 데이터셋 메타데이터에 대한 효과적인 버전 관리(Version Control) 기능을 제공한다. 그러나 대규모 바이너리 데이터셋(Large Binary Dataset)을 일반적인 깃 저장소(Git Repository)에 직접 저장하면 저장소 크기(Repository Size)가 증가하고 운영 효율성(Operational Efficiency)이 저하될 수 있다. AI 프로젝트는 깃에서 관리되는 경량 데이터셋 참조(Lightweight Dataset Reference)와 전용 저장 및 버전 관리 메커니즘(Dedicated Storage and Versioning Mechanism)을 통해 보존되는 대규모 데이터 아티팩트를 구분해야 한다.

깃 대용량 파일 저장소(Git Large File Storage, Git LFS)는 추적되는 대용량 파일을 경량 포인터 파일(Lightweight Pointer File)로 대체하고 실제 파일 내용을 별도로 저장함으로써 깃의 기능을 확장한다. 이러한 접근 방식은 익숙한 깃 워크플로우(Git Workflow) 내에서 중간 규모의 데이터셋(Moderately Sized Dataset)과 바이너리 아티팩트(Binary Artifact)를 관리할 수 있도록 지원한다. 그러나 재현성은 여전히 참조된 객체(Referenced Object)의 지속적인 가용성(Continued Availability)과 원격 저장소(Remote Storage)의 적절한 관리에 의존한다.

데이터 버전 제어(Data Version Control, DVC)는 데이터셋, 모델 아티팩트(Model Artifact), 기계학습 파이프라인(Machine Learning Pipeline)을 관리하기 위한 특화된 메커니즘을 제공한다. DVC는 깃을 통해 추적할 수 있는 경량 메타데이터 참조(Lightweight Metadata Reference)를 유지하는 동시에 대규모 아티팩트를 로컬 캐시(Local Cache) 또는 원격 저장소에 저장한다. 이러한 분리 구조(Separation Structure)를 통해 개발자는 특정 데이터셋 상태(Dataset State)를 해당 소스 코드 개정 버전(Source Code Revision)과 연결할 수 있다.

DVC는 데이터 처리 단계(Data Processing Stage), 의존성(Dependency), 매개변수(Parameter), 생성된 출력(Generated Output) 사이의 관계를 기술하는 파이프라인 정의(Pipeline Definition)도 지원한다. 상위 단계 데이터셋(Upstream Dataset) 또는 전처리 구성이 변경되면 영향을 받는 단계(Affected Stage)를 식별하고 다시 실행할 수 있다. 이러한 기능은 입력 아티팩트(Input Artifact)와 출력 아티팩트(Output Artifact) 사이의 추적 가능한 관계를 보존하면서 데이터 버전 관리를 자동화된 파이프라인 실행(Automated Pipeline Execution)과 통합하는 데 도움이 된다.

클라우드 객체 저장소(Cloud Object Storage)는 대규모 데이터셋 관리(Large-scale Dataset Management)를 위한 또 다른 실용적인 기반을 제공한다. 객체 버전 관리(Object Versioning), 불변 저장 정책(Immutable Storage Policy), 접근 제어(Access Control)를 지원하는 서비스는 과거 데이터 상태(Historical Data State)를 보존할 수 있다. 그러나 객체 수준 버전 관리(Object-level Versioning)만으로는 반드시 일관된 데이터셋 스냅샷(Dataset Snapshot)이 정의되는 것은 아니다. 관련 객체를 특정 실험과 연결하려면 명시적인 매니페스트 또는 스냅샷 식별자(Snapshot Identifier)가 여전히 필요하다.

프레임워크 기반 워크플로우(Framework-based Workflow)는 명시적인 버전 참조(Explicit Version Reference)를 통해 데이터셋을 사용해야 한다. tf.data로 구성된 텐서플로(TensorFlow) 입력 파이프라인(Input Pipeline), 파이토치(PyTorch)의 Dataset 및 DataLoader 구성 요소, 잭스(JAX) 기반 데이터 처리 워크플로우(Data Processing Workflow)는 버전이 관리되는 매니페스트 또는 통제된 저장 위치(Controlled Storage Location)로부터 입력 데이터를 확보해야 한다. 프레임워크 독립적 데이터셋 식별(Framework-independent Dataset Identification)은 서로 다른 학습 구현(Training Implementation) 사이의 일관된 비교도 지원한다.

데이터셋 버전 식별자(Dataset Version Identifier)는 구성 기반 학습 워크플로우(Config-driven Training Workflow)에 통합되어야 한다. 학습 구성(Training Configuration)은 실행에 필요한 데이터셋 버전, 어노테이션 버전(Annotation Version), 분할 매니페스트, 전처리 구성(Preprocessing Configuration), 저장소 참조(Storage Reference)를 지정할 수 있다. 이러한 접근 방식은 학습 스크립트(Training Script)가 최신 데이터셋을 암묵적으로 선택하는 것을 방지하며, 기록된 구성(Recorded Configuration)으로부터 과거 실험(Historical Experiment)을 재구성할 수 있도록 한다.

실험 추적 시스템(Experiment Tracking System)은 모든 학습 실행(Training Run)을 해당 실행에 사용된 정확한 데이터셋 버전과 연결해야 한다. MLflow 및 Weights & Biases와 같은 플랫폼은 데이터셋 식별자(Dataset Identifier), 아티팩트 참조(Artifact Reference), 관련 메타데이터를 기록할 수 있다. 사용자 정의 추적 시스템(Custom Tracking System)은 구조화된 로그(Structured Log)에 동등한 정보를 보존할 수 있다. 이러한 기록은 학습 입력(Training Input), 모델 체크포인트(Model Checkpoint), 평가 결과(Evaluation Result), 배포 결정(Deployment Decision) 사이의 추적성(Traceability)을 확립한다.

데이터셋 검증(Dataset Validation)은 새로운 버전이 생성되거나 불러와질 때마다 수행되어야 한다. 자동화된 검사(Automated Check)는 파일 무결성(File Integrity), 스키마 호환성(Schema Compatibility), 어노테이션 완전성(Annotation Completeness), 클래스 분포(Class Distribution), 중복 샘플(Duplicate Sample), 분할 일관성(Partition Consistency)을 검증할 수 있다. 데이터셋 버전 간의 검증 통계(Validation Statistics)를 비교하면 계산 비용이 높은 학습을 시작하기 전에 예상하지 못한 변경 사항을 식별할 수 있으며, 데이터 관련 성능 변동(Data-related Performance Variation)에 대한 체계적인 조사도 지원할 수 있다.

데이터 계보(Data Lineage)는 원본 데이터 출처(Original Data Source), 중간 처리 단계(Intermediate Processing Stage), 어노테이션 개정(Annotation Revision), 최종 학습 데이터셋(Final Training Dataset) 사이의 관계를 기술한다. 데이터 계보 정보(Data Lineage Information)를 유지하면 개발자는 개별 데이터셋 버전이 어떠한 과정을 통해 생성되었는지 파악할 수 있다. 이러한 기능은 모델 실패(Model Failure)를 조사하거나 데이터 품질 문제(Data Quality Issue)를 수정하거나 조직의 감사 및 거버넌스 요구사항(Audit and Governance Requirement)을 충족할 때 특히 유용하다.

데이터셋에 수백만 개의 샘플 또는 대용량 멀티미디어 파일(Large Multimedia File)이 포함되면 저장 효율성(Storage Efficiency)의 중요성이 더욱 증가한다. 콘텐츠 주소 지정 저장소(Content-addressable Storage), 중복 제거(Deduplication), 증분 스냅샷(Incremental Snapshot), 공유 아티팩트 캐시(Shared Artifact Cache)는 불필요한 데이터 중복(Data Duplication)을 감소시킬 수 있다. 이러한 메커니즘은 각 버전과 관련된 고유한 메타데이터 및 샘플 구성을 보존하면서 여러 데이터셋 버전이 변경되지 않은 콘텐츠를 참조할 수 있도록 한다.

산업용 AI 워크플로우(Industrial AI Workflow)는 보안(Security), 개인정보 보호(Privacy), 데이터 보존(Retention), 접근 권한(Access Permission)을 함께 고려하는 데이터셋 버전 관리 정책(Dataset Versioning Policy)을 필요로 한다. 민감한 데이터(Sensitive Data)는 저장소 또는 실험 추적 플랫폼(Experiment Tracking Platform)에 무분별하게 복사되어서는 안 된다. 버전 식별자(Version Identifier)와 메타데이터는 보호 대상 정보(Protected Information)를 불필요하게 노출하지 않으면서 추적성을 제공해야 하며, 데이터 보존 정책(Data Retention Policy)은 법적 삭제 요구사항(Legal Deletion Requirement)과 데이터 거버넌스 요구사항(Data Governance Requirement)을 고려해야 한다.

견고한 프레임워크 기반 워크플로우(Robust Framework-based Workflow)는 데이터셋 버전을 소스 코드 개정 버전, 환경 잠금 파일(Environment Lock File), 난수 시드(Random Seed), 모델 구성(Model Configuration)과 함께 핵심 실험 아티팩트(First-class Experimental Artifact)로 취급한다. 데이터 버전 관리만으로 재현성을 독립적으로 보장할 수는 없지만, 재현성에 영향을 미치는 가장 중요한 의존성 중 하나를 제어할 수 있는 기반을 확립한다. 데이터셋 관리(Dataset Management)를 검증(Validation), 실험 추적(Experiment Tracking), 구성 기반 학습(Config-driven Training)과 통합함으로써 신뢰할 수 있고 감사 가능한 AI 개발 파이프라인(Auditable AI Development Pipeline)을 구축할 수 있다.

## 08.05 Code Versioning with Git

![](images/image6.png){width="7.268055555555556in" height="7.268055555555556in"}

![](images/image7.png){width="7.268055555555556in" height="7.268055555555556in"}

코드 버전 관리(Code Versioning)는 인공지능(Artificial Intelligence, AI) 및 기계학습(Machine Learning, ML) 워크플로우에서 재현성(Reproducibility), 추적성(Traceability), 협업(Collaboration)을 유지하기 위한 기본적인 엔지니어링 기법이다. AI 개발에는 모델 아키텍처(Model Architecture), 학습 알고리즘(Training Algorithm), 데이터 처리 절차(Data Processing Procedure), 평가 방법(Evaluation Method)에 대한 지속적인 수정이 포함된다. 체계적인 버전 관리(Version Control)가 없다면 특정 실험 결과(Experimental Result)를 생성한 정확한 구현(Implementation)을 식별하기가 점점 어려워진다.

깃(Git)은 개발자가 소프트웨어 개발 생애주기(Software Development Lifecycle) 전반에서 소스 코드(Source Code)의 변경 사항을 기록하고 구성하며 관리할 수 있도록 하는 분산 버전 관리 시스템(Distributed Version Control System)이다. 기존의 파일 백업 메커니즘(File Backup Mechanism)과 달리 깃은 구조화된 개발 이력(Development History)과 연속적인 코드 개정 버전(Code Revision) 사이의 관계를 보존한다. 이러한 기능은 반복적인 실험(Iterative Experimentation)과 지속적인 프레임워크 기반 개발(Framework-based Development)이 포함된 AI 프로젝트에서 깃을 특히 유용하게 만든다.

깃 저장소(Git Repository)는 프로젝트 파일(Project File)과 과거 개정 버전(Historical Revision)을 관리하기 위한 중앙화된 논리적 구조(Centralized Logical Structure)를 제공하는 동시에 각 개발자가 저장소 이력(Repository History)의 로컬 복사본(Local Copy)을 유지할 수 있도록 한다. AI 개발에서 저장소에는 일반적으로 모델 정의(Model Definition), 학습 스크립트(Training Script), 전처리 모듈(Preprocessing Module), 평가 유틸리티(Evaluation Utility), 구성 파일(Configuration File), 의존성 명세(Dependency Specification), 문서(Documentation)가 포함된다. 이러한 구성 요소는 실험 워크플로우(Experimental Workflow)의 구현을 종합적으로 정의한다.

깃 커밋(Git Commit)은 특정 개발 단계(Development Stage)에서 추적되는 프로젝트 파일의 식별 가능한 스냅샷(Identifiable Snapshot)을 나타낸다. 각 커밋에는 내용과 메타데이터(Metadata)로부터 파생된 고유 식별자(Unique Identifier)가 연결되며, 작성자(Author), 생성 시간(Creation Time), 상위 커밋(Parent Commit)에 관한 정보도 포함된다. 학습 실험(Training Experiment)과 관련된 커밋 식별자(Commit Identifier)를 기록하면 개발자는 후속 조사 또는 재현을 위해 해당 커밋에 저장된 소스 코드를 검색할 수 있다.

의미 있는 커밋 구성(Meaningful Commit Organization)은 AI 개발 이력의 해석 가능성(Interpretability)을 향상시킨다. 모델 아키텍처, 최적화 설정(Optimization Setting), 데이터 전처리(Data Preprocessing), 평가 로직(Evaluation Logic)의 변경은 실용적으로 가능한 경우 논리적으로 독립된 커밋(Logically Independent Commit)으로 기록되어야 한다. 설명적인 커밋 메시지(Descriptive Commit Message)는 각 변경의 목적을 명확하게 설명해야 한다. 이러한 접근 방식은 관찰된 실험 성능(Experimental Performance)의 차이에 어떠한 구현 변경(Implementation Change)이 영향을 미쳤는지 개발자가 식별하는 데 도움이 된다.

깃 작업 디렉터리(Git Working Directory), 스테이징 영역(Staging Area), 커밋된 저장소 이력(Committed Repository History)은 소스 코드 개발의 서로 다른 상태를 나타낸다. 현재 깃 커밋 식별자가 변경되지 않았더라도 학습 스크립트는 아직 커밋되지 않은 수정된 파일(Modified File)을 실행할 수 있다. 따라서 재현 가능한 워크플로우(Reproducible Workflow)는 커밋 식별자가 전체 실행 상태(Execution State)를 기록한다고 가정하는 대신 커밋된 소스 코드(Committed Source Code)와 커밋되지 않은 변경 사항(Uncommitted Modification)을 구분해야 한다.

공식적인 학습 실험(Formal Training Experiment), 벤치마크 평가(Benchmark Evaluation), 운영 모델 개발(Production Model Development)을 수행할 때는 변경 사항이 없는 작업 디렉터리(Clean Working Directory)를 유지하는 것이 특히 바람직하다. 실험을 시작하기 전에 자동화된 검사(Automated Check)를 통해 추적 중인 파일(Tracked File)이 수정되었는지 또는 관련 미추적 파일(Untracked File)이 존재하는지 확인할 수 있다. 탐색적 실험(Exploratory Experiment)에서 커밋되지 않은 변경 사항이 필요한 경우 해당 패치(Patch)와 추가 파일(Additional File)을 실험 기록(Experimental Record)과 함께 보존해야 한다.

깃 브랜치(Git Branch)는 병렬 실험(Parallel Experimentation)과 협업 기반 구현(Collaborative Implementation)을 지원하는 격리된 개발 이력(Isolated Development History)을 제공한다. 개발자는 대체 모델 아키텍처(Alternative Model Architecture), 최적화 전략(Optimization Strategy), 프레임워크 마이그레이션(Framework Migration), 데이터 처리 개선(Data Processing Improvement)을 위한 별도의 브랜치를 생성할 수 있다. 브랜치 기반 개발(Branch-based Development)은 실험적 변경과 안정적인 구현(Stable Implementation) 사이의 간섭을 감소시키면서 성공적인 변경 사항을 기본 개발 브랜치(Primary Development Branch)에 통합할 수 있도록 한다.

브랜치 이름(Branch Name)은 추가 커밋이 생성됨에 따라 브랜치 참조(Branch Reference)가 이동하므로 재현 가능한 실험 상태(Reproducible Experimental State)를 식별하기에 충분하지 않다. 따라서 학습 기록(Training Record)은 브랜치 이름에만 의존하지 않고 정확한 커밋 식별자를 보존해야 한다. 브랜치 정보(Branch Information)는 개발 맥락(Development Context)을 이해하는 데 여전히 유용하지만, 불변 커밋 참조(Immutable Commit Reference)는 과거 소스 코드를 재구성하기 위한 더욱 정밀한 기반을 제공한다.

깃 태그(Git Tag)는 프레임워크 릴리스(Framework Release), 검증된 학습 파이프라인(Validated Training Pipeline), 벤치마크 기준선(Benchmark Baseline), 운영 모델 버전(Production Model Version)과 같은 중요한 저장소 개정 버전에 대한 이름이 지정된 참조(Named Reference)를 제공한다. 주석이 포함된 태그(Annotated Tag)는 추가적인 릴리스 정보(Release Information)와 설명 메시지(Descriptive Message)를 보존할 수 있다. 태그가 변경되지 않도록 보호되면 개발, 검증, 배포 워크플로우 전반에서 승인된 구현 상태(Approved Implementation State)를 식별하기 위한 편리하고 안정적인 참조를 제공한다.

협업 기반 AI 개발(Collaborative AI Development)에서는 여러 브랜치의 변경 사항을 통합해야 하는 경우가 빈번하다. 깃은 개발 이력을 결합하거나 재구성하기 위한 메커니즘으로 병합(Merging)과 리베이스(Rebasing)를 지원한다. 이러한 연산은 구현 차이(Implementation Difference)를 발생시키거나 커밋 식별자를 변경할 수 있다. 실험 기록은 실행 과정에서 사용된 정확한 개정 버전을 유지해야 하며, 이후 개발 이력이 재구성되더라도 참조된 커밋(Referenced Commit)에 지속적으로 접근할 수 있어야 한다.

풀 리퀘스트(Pull Request)와 코드 검토 프로세스(Code Review Process)는 버전이 관리되는 AI 프로젝트(Version-controlled AI Project)의 신뢰성을 강화한다. 제안된 변경 사항(Proposed Change)은 정확성(Correctness), 유지보수성(Maintainability), 수치적 일관성(Numerical Consistency), 데이터 누출 위험(Data Leakage Risk), 기존 학습 워크플로우와의 호환성(Compatibility) 측면에서 검토될 수 있다. 자동화된 검증 결과(Automated Validation Result)도 제안된 변경 사항과 연결할 수 있다. 이러한 기법은 검증되지 않은 구현 변경(Unverified Implementation Change)이 안정적인 개발 브랜치 또는 운영 브랜치(Production Branch)에 통합되는 것을 방지하는 데 도움이 된다.

프레임워크 기반 AI 프로젝트(Framework-based AI Project)는 모델 정의, 학습 로직(Training Logic), 데이터 처리(Data Processing), 평가 유틸리티, 구성 관리(Configuration Management)를 분리하는 일관된 저장소 구조(Repository Structure)를 유지해야 한다. 모듈화된 구성(Modular Organization)은 구현 변경 사항을 더욱 쉽게 분리하고 검토할 수 있도록 한다. 텐서플로(TensorFlow), 파이토치(PyTorch), 잭스(JAX) 프로젝트는 서로 다른 내부 규칙(Internal Convention)을 사용할 수 있지만, 구조화된 소스 코드 관리(Structured Source Code Management)의 원칙은 모든 프레임워크에 적용될 수 있다.

학습 동작(Training Behavior)은 외부에서 제공되는 매개변수(Externally Supplied Parameter)에 크게 의존하므로 구성 파일은 실행 가능한 소스 코드(Executable Source Code)와 함께 버전 관리되어야 한다. 학습률(Learning Rate), 배치 크기(Batch Size), 모델 아키텍처 설정(Model Architecture Setting), 최적화기 구성(Optimizer Configuration), 난수 시드(Random Seed), 데이터셋 참조(Dataset Reference)는 구조화된 구성 파일(Structured Configuration File)에 보존되어야 한다. 이러한 접근 방식은 문서화되지 않은 명령줄 인수(Undocumented Command-line Argument) 또는 학습 스크립트 내부에서 수동으로 수정된 값에 대한 의존성을 감소시킨다.

환경 명세(Environment Specification) 역시 소스 코드 개정 버전과 연결되어야 한다. environment.yml, requirements.txt, 의존성 잠금 파일(Dependency Lock File), 도커파일(Dockerfile)과 같은 파일은 중요한 소프트웨어 실행 조건(Software Execution Condition)을 정의한다. 이러한 명세를 저장소 내부에서 유지하면 개발자는 특정 구현에 대해 의도된 소프트웨어 환경(Software Environment)을 재구성할 수 있다. 그러나 필요한 경우 외부 의존성(External Dependency)과 하드웨어 구성(Hardware Configuration)도 별도로 문서화되어야 한다.

데이터 버전 관리(Data Versioning)는 구현 개정 버전(Implementation Revision)과 데이터셋 상태(Dataset State) 사이의 명시적인 관계를 확립함으로써 깃 기반 소스 코드 관리(Git-based Source Code Management)를 보완한다. 대규모 데이터셋(Large-scale Dataset)은 일반적인 깃 저장소보다 전용 저장 시스템(Dedicated Storage System)을 통해 관리되어야 한다. 경량 데이터셋 매니페스트(Lightweight Dataset Manifest), DVC 메타데이터(DVC Metadata), 버전 식별자(Version Identifier)를 깃에 커밋하면 소스 코드와 데이터 참조(Data Reference)가 추적 가능한 개발 이력(Traceable Development History) 내에서 함께 발전할 수 있다.

모델 체크포인트(Model Checkpoint), 학습된 가중치(Trained Weight), 생성된 예측 결과(Generated Prediction), 대규모 학습 로그(Extensive Training Log)는 일반적으로 기존 깃 저장소에 직접 저장하기에 적합하지 않다. 이러한 아티팩트(Artifact)는 저장소 크기(Repository Size)를 증가시키고 일상적인 저장소 작업(Routine Repository Operation)의 효율성을 저하시킬 수 있다. 전용 아티팩트 저장소(Dedicated Artifact Storage), 모델 레지스트리(Model Registry), Git LFS 또는 DVC는 대용량 파일을 보존할 수 있으며, 깃은 특정 소스 코드 개정 버전과의 관계를 기술하는 경량 참조(Lightweight Reference)와 메타데이터를 유지할 수 있다.

.gitignore 파일은 의도적으로 추적하지 않는 파일(Intentionally Untracked File)을 일반적인 깃 작업에서 제외하기 위한 메커니즘을 제공한다. AI 프로젝트에서는 일반적으로 임시 파일(Temporary File), 로컬 가상 환경(Local Virtual Environment), 데이터셋 캐시(Dataset Cache), 생성된 체크포인트(Generated Checkpoint), 중간 학습 출력(Intermediate Training Output)을 제외한다. 그러나 필수 구성 파일(Essential Configuration File), 의존성 명세, 재현성 메타데이터(Reproducibility Metadata)가 의도하지 않게 누락되지 않도록 제외 정책(Exclusion Policy)을 신중하게 설계해야 한다.

AI 소스 코드 저장소(AI Source Code Repository)를 유지할 때 보안 고려사항(Security Consideration)은 필수적이다. 인증 자격 증명(Authentication Credential), API 키(API Key), 접근 토큰(Access Token), 데이터베이스 비밀번호(Database Password), 민감한 데이터셋(Sensitive Dataset)은 깃에 커밋되어서는 안 된다. 환경 변수(Environment Variable)와 전용 비밀정보 관리 시스템(Dedicated Secret Management System)은 더욱 안전한 대안을 제공한다. 깃은 과거 개정 버전을 보존하므로 최신 커밋에서 민감한 정보(Sensitive Information)를 제거하더라도 저장소 이력에 존재하는 해당 정보까지 자동으로 제거되는 것은 아니다.

실험 추적 시스템(Experiment Tracking System)은 학습 실행(Training Run)이 시작될 때마다 깃 메타데이터(Git Metadata)를 자동으로 수집해야 한다. 관련 정보에는 커밋 식별자, 브랜치 이름, 저장소 참조(Repository Reference), 작업 디렉터리 상태(Working Directory Status), 관련 구성 버전(Configuration Version)이 포함될 수 있다. 이러한 기록을 학습 지표(Training Metric) 및 모델 아티팩트(Model Artifact)와 통합하면 개발자는 구현 변경 사항과 관찰된 실험 결과 사이의 직접적인 관계(Direct Relationship)를 확립할 수 있다.

지속적 통합 시스템(Continuous Integration System, CI)은 깃 기반 버전 관리를 자동화된 검증 워크플로우(Automated Validation Workflow)로 확장할 수 있다. 소스 코드 변경 사항이 제출될 때마다 자동화된 파이프라인(Automated Pipeline)은 단위 테스트(Unit Test), 의존성 검사(Dependency Check), 코드 형식 검증(Formatting Validation), 소규모 학습 실험(Small-scale Training Experiment)을 실행할 수 있다. 이러한 절차는 계산 비용이 높은 실험(Computationally Expensive Experiment)을 시작하기 전에 구현 회귀(Implementation Regression)를 식별하는 데 도움이 되며, 특정 저장소 개정 버전이 사전에 정의된 품질 요구사항(Predefined Quality Requirement)을 충족한다는 근거를 제공한다.

회귀 테스트(Regression Testing)는 사소해 보이는 구현 변경도 수치 결과(Numerical Result)에 영향을 미칠 수 있으므로 AI 학습 파이프라인을 수정할 때 특히 중요하다. 버전이 관리되는 테스트 사례(Version-controlled Test Case)는 텐서 차원(Tensor Dimension), 전처리 동작(Preprocessing Behavior), 손실 계산(Loss Calculation), 기울기 전파(Gradient Propagation), 평가 지표(Evaluation Metric)를 검증할 수 있다. 결정론적 테스트 구성(Deterministic Test Configuration)과 사전에 정의된 수치 허용 오차(Predefined Numerical Tolerance)는 의도하지 않은 구현 회귀와 허용 가능한 계산 변동(Computational Variation)을 구분하는 데 도움이 된다.

깃은 git diff, git log, git blame, git bisect와 같은 명령을 통해 과거 구현 변경 사항에 대한 체계적인 조사(Systematic Investigation)도 지원한다. 이러한 메커니즘을 통해 개발자는 개정 버전을 비교하고 수정 이력(Modification History)을 검토하며 새롭게 발생한 오류(Newly Introduced Failure)와 관련된 커밋을 식별할 수 있다. AI 워크플로우에서 이러한 기능은 모델 정확도 저하(Declining Model Accuracy), 불안정한 학습 동작(Unstable Training Behavior), 예상하지 못한 추론 성능(Inference Performance)의 변경을 조사할 때 유용하다.

외부 소스 코드 의존성(External Source Code Dependency)은 추가적인 버전 관리 고려사항(Versioning Consideration)을 요구한다. 예를 들어 깃 서브모듈(Git Submodule)은 저장소가 다른 저장소의 특정 커밋을 참조할 수 있도록 한다. 깃에서 직접 설치되는 의존성도 지속적으로 변경되는 브랜치 대신 명시적인 개정 버전(Explicit Revision)을 참조해야 한다. 필요한 시점에 과거 구현을 재구성할 수 있도록 참조된 저장소(Referenced Repository)와 커밋에 지속적으로 접근할 수 있어야 한다.

산업용 AI 개발(Industrial AI Development)은 조직 거버넌스(Organizational Governance), 접근 제어(Access Control), 릴리스 관리(Release Management), 장기 유지보수(Long-term Maintenance)를 지원하는 소스 코드 버전 관리 정책(Source Code Versioning Policy)을 필요로 한다. 보호된 브랜치(Protected Branch), 의무적인 코드 검토(Mandatory Code Review), 통제된 릴리스 태그(Controlled Release Tag), 서명된 커밋(Signed Commit)은 구현 무결성(Implementation Integrity)을 강화할 수 있다. 승인된 소스 코드 개정 버전을 검증된 모델 아티팩트(Validated Model Artifact)와 연결하면 배포 승인(Deployment Authorization), 사고 조사(Incident Investigation), 통제된 롤백 절차(Controlled Rollback Procedure)도 지원할 수 있다.

깃 기반 코드 버전 관리(Git-based Code Versioning)만으로는 완전한 실험 재현성(Complete Experimental Reproducibility)을 보장할 수 없다. 학습 결과(Training Outcome)는 데이터셋, 소프트웨어 환경, 난수 상태(Random State), 하드웨어 구성, 실행 설정(Execution Setting)에도 의존하기 때문이다. 견고한 프레임워크 기반 워크플로우(Robust Framework-based Workflow)는 깃을 데이터 버전 관리, 환경 고정(Environment Locking), 결정론적 학습(Deterministic Training), 실험 추적(Experiment Tracking), 구성 기반 실행(Config-driven Execution)과 통합한다. 이러한 기법을 함께 적용함으로써 재현 가능한 AI 개발(Reproducible AI Development)을 위한 투명하고 유지보수 가능하며 감사 가능한 기반(Auditable Foundation)을 확립할 수 있다.

## 08.06 Config Driven Training [w/Code]

![](images/image8.png){width="7.268055555555556in" height="7.268055555555556in"}

![](images/image9.png){width="7.268055555555556in" height="7.268055555555556in"}

구성 기반 학습(Config-driven Training)은 인공지능(Artificial Intelligence, AI) 및 기계학습(Machine Learning, ML) 워크플로우에서 실험 설정(Experimental Setting)을 실행 가능한 학습 로직(Executable Training Logic)과 분리하는 엔지니어링 접근 방식(Engineering Approach)이다. 모델 매개변수(Model Parameter), 데이터셋 위치(Dataset Location), 최적화 설정(Optimization Setting)을 소스 코드(Source Code)에 직접 삽입하는 대신 개발자는 외부 구성 파일(External Configuration File)을 통해 이러한 요소를 정의한다. 이러한 분리는 재현성(Reproducibility), 유연성(Flexibility), 유지보수성(Maintainability), 실험 추적성(Experimental Traceability)을 향상시킨다.

전통적인 학습 스크립트(Traditional Training Script)는 모델 아키텍처(Model Architecture), 학습률(Learning Rate), 배치 크기(Batch Size), 실행 조건(Execution Condition)을 결정하는 하드코딩된 매개변수(Hardcoded Parameter)를 포함하는 경우가 많다. 이러한 접근 방식은 초기 실험(Initial Experimentation)에서는 편리할 수 있지만 프로젝트 규모가 확대됨에 따라 관리하기가 점점 어려워진다. 구성 기반 학습은 각 실험을 제어하는 설정에 대한 명시적이고 구조화된 표현(Explicit and Structured Representation)을 확립함으로써 이러한 한계를 해결한다.

학습 구성(Training Configuration)은 의도된 실험 조건(Experimental Condition)에 대한 선언적 명세(Declarative Specification)로 기능한다. 학습 구성은 개별 계산 연산(Computational Operation)이 어떻게 구현되는지를 반드시 정의하지 않으면서 무엇이 실행되어야 하는지를 기술한다. 학습 엔진(Training Engine)은 이러한 설정을 해석하고 필요한 구성 요소(Component)를 구축한다. 이러한 구분을 통해 개발자는 기반 학습 구현(Underlying Training Implementation)을 반복적으로 변경하지 않고도 실험 조건을 수정할 수 있다.

구성 파일(Configuration File)은 일반적으로 YAML, JSON 또는 TOML 형식을 사용하여 표현된다. YAML은 복잡한 AI 워크플로우에 적합한 가독성 높은 계층적 구조(Hierarchical Structure)를 제공하며, JSON은 프로그래밍 언어(Programming Language)와 자동화 시스템(Automated System) 전반에서 폭넓은 호환성(Compatibility)을 제공한다. TOML은 명확성과 예측 가능한 구문(Predictable Syntax)을 강조하는 대체 표현 방식(Alternative Representation)을 제공한다. 선택된 형식은 일관된 구문 분석(Parsing), 검증(Validation), 버전 관리(Version Control), 기존 개발 도구(Development Tool)와의 통합을 지원해야 한다.

포괄적인 학습 구성(Comprehensive Training Configuration)은 실험 설정을 데이터셋(Dataset), 모델(Model), 최적화(Optimization), 평가(Evaluation), 실행 환경(Execution Environment), 아티팩트 관리(Artifact Management)를 나타내는 논리적 영역(Logical Section)으로 구성해야 한다. 계층적 구성(Hierarchical Organization)은 가독성(Readability)을 향상시키고 서로 다른 목적을 수행하는 매개변수 사이의 모호성(Ambiguity)을 감소시킨다. 일관된 명명 규칙(Naming Convention)은 개발자가 구성 요소와 해당 소프트웨어 구성 요소 사이의 관계를 이해하는 데에도 도움이 된다.

데이터셋 구성(Dataset Configuration)은 일반적으로 데이터셋 식별자(Dataset Identifier), 저장 위치(Storage Location), 어노테이션 버전(Annotation Version), 분할 정의(Partition Definition), 전처리 요구사항(Preprocessing Requirement)을 지정한다. 구성 기반 워크플로우(Config-driven Workflow)는 학습 스크립트가 최신 데이터셋을 자동으로 선택하도록 허용하는 대신 명시적인 데이터셋 버전(Explicit Dataset Version)을 참조한다. 이러한 접근 방식은 학습 입력(Training Input)과 실험 결과(Experimental Result) 사이의 추적 가능한 관계(Traceable Relationship)를 확립하면서 여러 모델 구현(Model Implementation) 간의 신뢰할 수 있는 비교를 지원한다.

모델 구성(Model Configuration)은 학습 시스템(Learning System)의 아키텍처와 구조적 특성(Structural Characteristic)을 정의한다. 애플리케이션에 따라 이러한 설정에는 모델 계열(Model Family), 계층 차원(Layer Dimension), 활성화 함수(Activation Function), 입력 해상도(Input Resolution), 사전 학습 가중치 참조(Pretrained Weight Reference), 출력 차원(Output Dimension)이 포함될 수 있다. 아키텍처 설정(Architecture Setting)을 구현 로직(Implementation Logic)과 분리하면 소스 코드의 상당 부분을 중복 작성하지 않고도 공유 학습 파이프라인(Shared Training Pipeline)을 통해 호환 가능한 모델 변형(Model Variant)을 구축할 수 있다.

최적화 구성(Optimization Configuration)은 모델 학습(Model Learning)을 제어하는 매개변수를 기술한다. 일반적인 설정에는 최적화기 유형(Optimizer Type), 학습률, 가중치 감쇠(Weight Decay), 모멘텀(Momentum), 기울기 클리핑 임계값(Gradient Clipping Threshold), 학습률 스케줄링 정책(Learning Rate Scheduling Policy)이 포함된다. 사소한 변경도 수렴 동작(Convergence Behavior)에 상당한 영향을 미칠 수 있으므로 이러한 매개변수는 명시적으로 표현되어야 한다. 최적화 설정을 보존하면 개발자는 과거 실험(Historical Experiment)과 관련된 학습 조건(Learning Condition)을 재구성할 수 있다.

학습 실행 설정(Training Execution Setting)은 에포크 수(Epoch Count), 배치 크기, 기울기 누적 단계(Gradient Accumulation Step), 체크포인트 간격(Checkpoint Interval), 조기 종료 조건(Early Stopping Condition)과 같은 운영 특성(Operational Characteristic)을 정의한다. 이러한 매개변수는 계산 자원 소비(Computational Resource Consumption)와 모델 학습 진행 과정(Training Progression)에 영향을 미친다. 명시적인 구성(Explicit Configuration)을 통해 개발 조직은 실험 결과를 분석할 때 학습 알고리즘(Learning Algorithm)의 변경과 실행 정책(Execution Policy)의 변경을 구분할 수 있다.

무작위성 제어(Randomness Control)는 학습 구성에 직접 통합되어야 한다. 난수 시드(Random Seed), 결정론적 실행 플래그(Deterministic Execution Flag), 데이터 샘플링 정책(Data Sampling Policy), 데이터 증강 무작위성 설정(Augmentation Randomness Setting)은 식별 가능한 구성 요소(Identifiable Configuration Element)로 기록되어야 한다. 이러한 설정을 중앙화(Centralization)하면 서로 다른 구성 요소 사이의 불일치(Inconsistency)를 감소시키고 텐서플로(TensorFlow), 파이토치(PyTorch), 잭스(JAX)가 제공하는 프레임워크별 재현성 메커니즘(Framework-specific Reproducibility Mechanism)을 보완할 수 있다.

하드웨어 및 수치 정밀도 설정(Hardware and Numerical Precision Setting)은 또 다른 중요한 구성 범주(Configuration Category)를 나타낸다. 장치 선택(Device Selection), GPU 수(GPU Count), 분산 실행 전략(Distributed Execution Strategy), 혼합 정밀도 정책(Mixed Precision Policy), 수치 가속 옵션(Numerical Acceleration Option)은 학습 동작(Training Behavior)에 영향을 미칠 수 있다. 이러한 설정을 기록하면 의도된 실행 조건을 확립할 수 있다. 다만 요청된 구성이 성공적으로 적용되었는지 검증하기 위해 실제 하드웨어 정보(Hardware Information)와 런타임 기능(Runtime Capability)도 함께 기록해야 한다.

텐서플로 및 케라스(Keras) 워크플로우는 외부 구성을 사용하여 모델 아키텍처, 최적화기(Optimizer), 콜백(Callback), tf.data 입력 파이프라인(Input Pipeline)을 구축할 수 있다. 구성 매개변수(Configuration Parameter)는 모델 컴파일(Model Compilation)과 학습 이전에 프레임워크별 객체(Framework-specific Object)로 변환될 수 있다. 이러한 접근 방식은 일관된 초기화(Initialization), 평가, 체크포인팅(Checkpointing) 절차를 유지하면서 공통 학습 구현(Common Training Implementation)이 여러 실험 시나리오(Experimental Scenario)를 지원할 수 있도록 한다.

파이토치 워크플로우(PyTorch Workflow)는 Dataset 및 DataLoader 구성 요소, 신경망 모듈(Neural Network Module), 손실 함수(Loss Function), 최적화기, 학습 루프(Training Loop)를 초기화하기 위해 구성 기반 아키텍처(Config-driven Architecture)를 빈번하게 활용한다. 파이토치는 사용자 정의 실행 동작(Custom Execution Behavior)을 정의하는 데 상당한 유연성을 제공하므로 구성 관리(Configuration Management)는 실험 매개변수(Experimental Parameter)가 서로 관련 없는 구현 파일(Implementation File)과 수동으로 수정된 학습 스크립트에 분산되는 것을 방지하는 데 도움이 된다.

잭스 및 플랙스(Flax) 워크플로우는 함수형 프로그래밍(Functional Programming)이 계산 입력(Computational Input)과 상태(State)의 명시적인 표현을 장려하기 때문에 구성 기반 학습의 이점을 얻을 수 있다. 구성 파일은 모델 구조(Model Structure), 난수 키 초기화(Random Key Initialization), 최적화기 변환(Optimizer Transformation), 컴파일 설정(Compilation Setting), 장치 분할 전략(Device Partitioning Strategy)을 정의할 수 있다. 이러한 설정을 함수형 구현(Functional Implementation)과 분리하여 유지하면 실험 일관성(Experimental Consistency)이 향상되고 대체 학습 조건(Alternative Training Condition)에 대한 체계적인 탐색(Systematic Exploration)이 가능해진다.

하이드라(Hydra) 및 오메가콘프(OmegaConf)와 같은 구성 관리 프레임워크(Configuration Management Framework)는 계층적 구성(Hierarchical Configuration)을 구축하고 조작하기 위한 고급 기능(Advanced Capability)을 제공한다. 이러한 도구는 구성 합성(Configuration Composition), 매개변수 재정의(Parameter Override), 보간(Interpolation), 구조화된 구성 정의(Structured Configuration Definition)를 지원한다. 이러한 메커니즘은 AI 프로젝트가 공통 개발 저장소(Common Development Repository) 내에서 여러 데이터셋, 모델 아키텍처, 하드웨어 환경(Hardware Environment), 실험 시나리오를 유지할 때 특히 유용하다.

구성 합성(Configuration Composition)은 재사용 가능한 구성 조각(Reusable Configuration Fragment)을 결합하여 완전한 실험 명세(Complete Experimental Specification)를 생성할 수 있도록 한다. 프로젝트는 데이터셋, 모델 계열, 최적화 전략(Optimization Strategy), 실행 환경을 위한 별도의 구성 파일을 유지할 수 있다. 개발자는 실험 요구사항(Experimental Requirement)에 따라 이러한 구성 요소를 조합할 수 있다. 이러한 접근 방식은 중복된 구성 내용(Duplicated Configuration Content)을 감소시키고 대규모 관련 실험 집합(Collection of Related Experiments) 전반의 유지보수를 단순화한다.

기본값(Default Value)은 구성 기반 학습을 위한 편리한 기반을 제공하지만 그 동작은 신중하게 제어되어야 한다. 프레임워크 기본값(Framework Default)과 애플리케이션 기본값(Application Default)은 소프트웨어가 발전함에 따라 변경될 수 있다. 따라서 재현 가능한 워크플로우는 사용자가 명시적으로 제공하거나 원본 구성 파일(Original Configuration File)에 정의된 매개변수만 기록하는 대신 실행 과정에서 실제로 사용된 완전히 해석된 구성(Fully Resolved Configuration)을 보존해야 한다.

명령줄 재정의(Command-line Override)는 개발자가 기반 구성 파일을 수정하지 않고도 선택된 구성 매개변수를 변경할 수 있도록 한다. 이러한 기능은 탐색적 실험(Exploratory Experiment), 자동화된 벤치마크 실행(Automated Benchmark Execution), 하이퍼파라미터 최적화(Hyperparameter Optimization)에 유용하다. 그러나 저장된 구성(Stored Configuration)과 학습 과정에서 실제로 사용된 설정 사이의 불일치를 방지하기 위해 적용된 모든 재정의(Effective Override)는 최종 실험 기록(Final Experiment Record)에 포함되어야 한다.

구성 우선순위(Configuration Precedence)는 여러 구성 출처(Configuration Source)가 결합될 때 충돌하는 설정(Conflicting Setting)이 어떻게 해결되는지를 정의한다. 프로젝트 기본값(Project Default), 환경별 구성 파일(Environment-specific Configuration File), 실험 구성(Experiment Configuration), 명령줄 재정의는 동일한 매개변수에 대해 서로 다른 값을 지정할 수 있다. 명확한 우선순위 정책(Precedence Policy)을 확립하면 예측 가능한 동작(Predictable Behavior)을 보장하고 숨겨진 구성 변경(Hidden Configuration Change)이 반복적인 학습 실행(Repeated Training Run) 전반의 재현성을 저해하는 것을 방지할 수 있다.

구성 검증(Configuration Validation)은 계산 비용이 높은 학습(Computationally Expensive Training)을 시작하기 전에 수행되어야 한다. 검증 메커니즘(Validation Mechanism)은 필수 필드(Required Field), 매개변수 유형(Parameter Type), 허용 가능한 수치 범위(Acceptable Numerical Range), 지원되는 모델 이름(Supported Model Name), 관련 설정 사이의 호환성을 검증할 수 있다. 구조화된 구성 스키마(Structured Configuration Schema)는 유효하지 않거나 불완전한 실험 명세(Experimental Specification)를 조기에 식별함으로써 실행 실패(Execution Failure)와 불필요한 컴퓨팅 자원 소비(Computing Resource Consumption)를 감소시키는 데 도움이 된다.

구성 검증은 기본적인 데이터 유형 검사(Data Type Checking)만으로 검증할 수 없는 의미적 관계(Semantic Relationship)도 고려해야 한다. 예를 들어 모델 출력 차원(Model Output Dimension)은 데이터셋 클래스 정의(Dataset Class Definition)와 일치해야 하며, 분산 배치 크기(Distributed Batch Size)는 의도된 분할 전략(Partitioning Strategy)을 따라야 하고, 혼합 정밀도 설정(Mixed Precision Setting)은 선택된 하드웨어에서 지원되어야 한다. 이러한 검사는 자동화된 학습 파이프라인(Automated Training Pipeline)의 운영 신뢰성(Operational Reliability)을 강화한다.

하이퍼파라미터 최적화 워크플로우(Hyperparameter Optimization Workflow)는 사전에 정의된 탐색 공간(Predefined Search Space)으로부터 실험 구성을 자동으로 생성함으로써 구성 기반 학습을 확장할 수 있다. 격자 탐색(Grid Search), 무작위 탐색(Random Search), 베이지안 최적화(Bayesian Optimization), 기타 최적화 전략은 서로 다른 매개변수 조합(Parameter Combination)을 생성할 수 있다. 생성된 각 구성에는 식별 가능한 실험 참조(Identifiable Experiment Reference)가 할당되어야 하며, 이를 통해 최적화 결과(Optimization Result)를 실행 과정에서 사용된 정확한 설정까지 추적할 수 있다.

깃 기반 버전 관리(Git-based Version Control)는 학습 구성 파일(Training Configuration File)을 관리하기 위한 자연스러운 기반을 제공한다. 구성 변경 사항(Configuration Change)은 검토 및 비교될 수 있으며 특정 소스 코드 개정 버전(Source Code Revision)과 연결될 수 있다. 안정적인 기준 구성(Stable Baseline Configuration)을 실험적 변형(Experimental Variation)과 분리하면 검증된 학습 조건(Validated Training Condition)을 보존하는 데 도움이 된다. 구성 버전 관리(Configuration Versioning)는 개발 조직이 매개변수 변경(Parameter Modification)이 모델 정확도(Model Accuracy), 수렴(Convergence), 계산 효율성(Computational Efficiency)에 어떠한 영향을 미치는지 조사할 수 있도록 한다.

실험 추적 시스템(Experiment Tracking System)은 성능 지표(Performance Metric), 데이터셋 식별자, 깃 커밋 참조(Git Commit Reference), 환경 명세(Environment Specification), 모델 체크포인트(Model Checkpoint)와 함께 완전히 해석된 학습 구성(Fully Resolved Training Configuration)을 자동으로 보존해야 한다. 구성 정보(Configuration Information)를 구조화된 형식(Structured Format)으로 기록하면 실험 간 자동화된 비교(Automated Comparison)가 가능해진다. 또한 동등한 설정(Equivalent Setting)을 사용하도록 의도된 학습 실행 사이에서 예상하지 못한 차이가 발생할 경우 과거 실험에 대한 조사(Historical Investigation)를 지원한다.

구성 기반 워크플로우는 이식 가능한 실험 설정(Portable Experimental Setting)과 환경별 운영 정보(Environment-specific Operational Information)를 구분해야 한다. 저장소 경로(Storage Path), 인증 자격 증명(Authentication Credential), 네트워크 엔드포인트(Network Endpoint), 컴퓨팅 자원 할당(Computing Resource Assignment)은 실행 환경에 따라 달라질 수 있다. 환경 변수(Environment Variable)와 통제된 런타임 치환(Controlled Runtime Substitution)은 이러한 차이를 수용할 수 있으며, 민감한 정보(Sensitive Information)는 버전이 관리되는 구성 파일(Version-controlled Configuration File)과 공개적으로 접근 가능한 실험 기록(Publicly Accessible Experiment Record) 외부에서 관리되어야 한다.

견고한 구성 기반 학습 워크플로우(Robust Config-driven Training Workflow)는 구성 파일을 보조 문서(Supplementary Documentation)가 아니라 핵심 실험 아티팩트(First-class Experimental Artifact)로 취급한다. 구성 관리만으로 재현성을 보장할 수는 없지만 의도된 학습 조건에 대한 명시적인 제어(Explicit Control)를 제공한다. 완전히 해석된 구성(Resolved Configuration)을 결정론적 실행(Deterministic Execution), 환경 고정(Environment Locking), 데이터 버전 관리(Data Versioning), 깃 기반 코드 관리(Git-based Code Management), 실험 추적(Experiment Tracking)과 통합함으로써 프레임워크 기반 AI 개발(Framework-based AI Development)을 위한 일관되고 감사 가능한 기반(Auditable Foundation)을 확립할 수 있다.

## 08.07 Reproducible Report Generation [w/Code]

![](images/image10.png){width="7.268055555555556in" height="7.268055555555556in"}

재현 가능한 보고서 생성(Reproducible Report Generation)은 인공지능(Artificial Intelligence, AI) 및 기계학습(Machine Learning, ML) 실험을 일관되고 추적 가능하며 반복 가능한 보고 프로세스(Reporting Process)를 통해 문서화할 수 있도록 하는 엔지니어링 기법(Engineering Practice)이다. 실험 결과(Experimental Result)를 수동으로 취합하여 문서를 작성하는 대신, 재현 가능한 보고(Reproducible Reporting)는 기록된 구성(Configuration), 성능 지표(Performance Metric), 모델 아티팩트(Model Artifact)를 구조화된 기술 보고서(Structured Technical Report)로 변환하기 위한 자동화된 메커니즘(Automated Mechanism)을 확립한다.

전통적인 실험 보고(Traditional Experiment Reporting)는 여러 출처에서 수치 결과(Numerical Result)를 수동으로 복사하고 시각화 자료(Visualization)를 선택하며 관찰 결과(Observation)를 요약하는 방식에 의존하는 경우가 많다. 이러한 활동은 전사 오류(Transcription Error), 일관되지 않은 형식(Inconsistent Formatting), 불완전한 문서화(Incomplete Documentation), 선택적 보고(Selective Reporting)가 발생할 가능성을 높인다. 재현 가능한 보고서 생성은 실험 근거(Experimental Evidence)와 결과 문서(Generated Documentation) 사이의 체계적인 관계(Systematic Relationship)를 확립함으로써 이러한 한계를 해결한다.

재현 가능한 보고서(Reproducible Report)는 선택된 결과를 독립적으로 제시하는 문서가 아니라 식별 가능한 실험 상태(Identifiable Experimental State)를 나타내야 한다. 보고서의 내용은 기록된 학습 조건(Training Condition), 데이터셋 버전(Dataset Version), 소스 코드 개정 버전(Source Code Revision), 평가 절차(Evaluation Procedure), 생성된 아티팩트(Generated Artifact)로부터 도출되어야 한다. 이러한 관계를 통해 개발자와 검토자(Reviewer)는 보고된 결론(Reported Conclusion)이 어떻게 도출되었는지, 그리고 기반 근거(Underlying Evidence)에 지속적으로 접근할 수 있는지를 확인할 수 있다.

구조화된 실험 메타데이터(Structured Experimental Metadata)는 자동화된 보고서 생성(Automated Report Generation)의 기반을 제공한다. 각 학습 실행(Training Run)은 실험 식별자(Experiment Identifier), 실행 타임스탬프(Execution Timestamp), 모델 구성(Model Configuration), 데이터셋 참조(Dataset Reference), 환경 명세(Environment Specification), 난수 시드(Random Seed), 관련 하드웨어 정보(Hardware Information)를 보존해야 한다. 이러한 기록을 기계 판독 가능한 형식(Machine-readable Format)으로 유지하면 보고 시스템(Reporting System)이 수동으로 작성된 설명에 의존하지 않고 실험 조건(Experimental Condition)을 검색하고 해석할 수 있다.

성능 지표(Performance Metric)는 학습 및 평가 과정 전체에서 표준화된 로깅 메커니즘(Standardized Logging Mechanism)을 통해 수집되어야 한다. 학습 손실(Training Loss), 검증 점수(Validation Score), 학습률(Learning Rate), 수렴 통계(Convergence Statistics), 추론 지연 시간(Inference Latency), 자원 활용률(Resource Utilization)은 구조화된 수치 데이터(Structured Numerical Data)로 기록될 수 있다. 보고 자동화(Reporting Automation)는 근본적으로 일관되지 않은 측정 방식(Measurement Practice)을 보완할 수 없으므로 일관된 지표 정의(Metric Definition), 측정 단위(Unit), 집계 절차(Aggregation Procedure)가 필수적이다.

MLflow 및 Weights & Biases와 같은 실험 추적 플랫폼(Experiment Tracking Platform)은 실험 매개변수(Experimental Parameter), 지표(Metric), 아티팩트 참조(Artifact Reference)를 기록하기 위한 중앙화된 메커니즘(Centralized Mechanism)을 제공한다. 재현 가능한 보고 워크플로우(Reproducible Reporting Workflow)는 애플리케이션 프로그래밍 인터페이스(Application Programming Interface, API) 또는 내보낸 데이터셋(Exported Dataset)을 통해 이러한 기록을 검색할 수 있다. 사용자 정의 실험 추적 시스템(Custom Experiment Tracking System)도 메타데이터 구조(Metadata Structure)와 검색 절차(Retrieval Procedure)가 일관되게 정의되어 있다면 동등한 기능을 제공할 수 있다.

보고 파이프라인(Reporting Pipeline)은 일반적으로 데이터 검색(Data Retrieval), 검증(Validation), 변환(Transformation), 분석(Analysis), 문서 렌더링(Document Rendering)을 식별 가능한 처리 단계(Identifiable Processing Stage)로 분리한다. 이러한 분리는 유지보수성(Maintainability)을 향상시키고 개별 단계를 독립적으로 테스트할 수 있도록 한다. 실험 기록(Experimental Record)이나 보고 요구사항(Reporting Requirement)이 변경되면 전체 보고 구현(Reporting Implementation)을 불필요하게 수정하지 않고도 영향을 받는 처리 단계(Affected Processing Stage)를 갱신할 수 있다.

보고서 템플릿(Report Template)은 AI 실험을 문서화하기 위한 일관된 구성 구조(Organizational Structure)를 확립한다. 기술 보고서(Technical Report)에는 실험 목표(Experimental Objective), 방법론(Methodology), 데이터셋 설명(Dataset Description), 모델 사양(Model Specification), 학습 구성(Training Configuration), 평가 결과(Evaluation Result), 한계(Limitation), 결론(Conclusion)이 포함될 수 있다. 템플릿 기반 생성(Template-based Generation)은 필요한 경우 애플리케이션별 정보(Application-specific Information)를 통합할 수 있도록 하면서 비교 가능한 실험(Comparable Experiment)이 일관된 영역을 사용하여 문서화되도록 보장한다.

JSON, YAML, CSV, Parquet와 같은 기계 판독 가능한 데이터 형식(Machine-readable Data Format)은 학습 시스템(Training System)과 보고 파이프라인 사이에서 실험 정보를 교환하기 위한 실용적인 메커니즘을 제공한다. 구조화된 형식(Structured Format)은 자동화된 구문 분석(Automated Parsing), 필터링(Filtering), 집계(Aggregation), 검증을 지원한다. 이러한 형식을 사용하면 서로 다른 실험에서 안정적으로 처리하기 어려울 수 있는 수동으로 해석된 콘솔 출력(Console Output)이나 비정형 로그 파일(Unstructured Log File)에 대한 의존성을 감소시킬 수 있다.

파이썬 기반 보고 워크플로우(Python-based Reporting Workflow)는 수치 처리(Numerical Processing)와 통계 분석(Statistical Analysis)을 위해 판다스(pandas), 넘파이(NumPy), 사이파이(SciPy)와 같은 라이브러리를 통합할 수 있다. 실험 기록은 사전에 정의된 보고 규칙(Predefined Reporting Rule)에 따라 로딩(Loading), 필터링, 집계, 변환될 수 있다. 기반 데이터(Underlying Data)와 함께 분석 코드(Analysis Code)를 보존하면 개발자는 계산 비용이 높은 모델 학습(Computationally Expensive Model Training)을 반복하지 않고도 보고된 통계(Reported Statistics)를 재현할 수 있다.

자동화된 시각화 생성(Automated Visualization Generation)은 재현 가능한 기술 보고(Reproducible Technical Reporting)의 중요한 구성 요소이다. 맷플롯립(Matplotlib) 및 플로틀리(Plotly)와 같은 라이브러리는 기록된 실험 데이터(Experimental Data)로부터 학습 곡선(Training Curve), 성능 비교(Performance Comparison), 오류 분포(Error Distribution), 자원 활용률 요약(Resource Utilization Summary)을 생성할 수 있다. 시각화 매개변수(Visualization Parameter), 축 정의(Axis Definition), 집계 방법(Aggregation Method), 필터링 규칙(Filtering Rule)은 보고서 개정(Report Revision) 전반에서 그래픽 표현(Graphical Representation)이 일관되게 유지되도록 보존되어야 한다.

실험에 확률적 학습 동작(Stochastic Training Behavior)이 포함되는 경우 통계적 보고(Statistical Reporting)는 개별적인 성능 측정값(Individual Performance Measurement)을 제시하는 수준을 넘어야 한다. 여러 난수 시드(Multiple Random Seeds)로부터 얻어진 결과는 평균(Mean), 표준편차(Standard Deviation), 신뢰구간(Confidence Interval), 기타 적절한 통계적 측정값(Statistical Measure)을 사용하여 요약할 수 있다. 자동화된 집계 절차(Automated Aggregation Procedure)는 보고된 성능이 선택적으로 선정된 학습 실행이 아니라 전체 실험 프로토콜(Experimental Protocol)을 반영하도록 하는 데 도움이 된다.

모델 비교 보고서(Model Comparison Report)는 일관된 평가 조건(Evaluation Condition)과 명확하게 정의된 비교 기준(Comparison Criterion)을 필요로 한다. 모델은 동등한 데이터셋 분할(Dataset Partition), 지표 구현(Metric Implementation), 관련 실행 제약조건(Execution Constraint)을 사용하여 평가되어야 한다. 자동화된 보고 시스템(Automated Reporting System)은 호환되지 않는 실험 조건(Incompatible Experimental Condition)을 식별하고 유효한 비교(Valid Comparison)와 방법론 또는 평가 환경(Evaluation Environment)의 차이로 인해 직접 비교할 수 없는 결과를 구분해야 한다.

구성 기반 보고서 생성(Config-driven Report Generation)은 외부 구성 파일(External Configuration File)을 통해 보고 동작(Reporting Behavior)을 제어할 수 있도록 한다. 이러한 파일은 실험 식별자, 선택된 지표(Selected Metric), 통계적 집계 방법(Statistical Aggregation Method), 비교 그룹(Comparison Group), 출력 형식(Output Format), 문서 템플릿(Document Template)을 지정할 수 있다. 보고 설정(Reporting Setting)을 구현 로직(Implementation Logic)과 분리하면 각 보고 절차(Reporting Procedure)에 대한 명시적인 문서화(Explicit Documentation)를 유지하면서 공통 보고 엔진(Common Reporting Engine)을 통해 여러 유형의 보고서를 생성할 수 있다.

깃 기반 버전 관리(Git-based Version Control)는 보고서 생성 스크립트(Report Generation Script), 문서 템플릿, 분석 함수(Analysis Function), 보고 구성(Reporting Configuration)에 적용되어야 한다. 지표 계산(Metric Calculation), 필터링 규칙, 문서 구조(Document Structure)의 변경은 실험 결과의 해석에 영향을 미칠 수 있다. 이러한 구성 요소의 개발 이력(Development History)을 보존하면 검토자는 특정 문서를 생성한 보고 구현을 식별하고 이전 보고 절차(Previous Reporting Procedure)를 재구성할 수 있다.

환경 고정(Environment Locking)은 소프트웨어 의존성(Software Dependency)이 수치 분석(Numerical Analysis), 시각화 렌더링(Visualization Rendering), 문서 형식 지정(Document Formatting)에 영향을 미칠 수 있으므로 보고서 생성에서도 동일하게 중요하다. 파이썬 패키지 버전(Python Package Version), 템플릿 엔진(Template Engine), 문서 변환기(Document Converter), 글꼴(Font), 관련 시스템 라이브러리(System Library)는 통제되어야 한다. 콘다 환경(Conda Environment), pip 의존성 잠금(pip Dependency Lock), 도커 컨테이너(Docker Container)는 서로 다른 컴퓨팅 시스템(Computing System)에서 일관된 보고 환경(Reporting Environment)을 보존하는 데 도움이 된다.

계산 노트북(Computational Notebook)은 실험 분석(Experimental Analysis), 설명 텍스트(Explanatory Text), 생성된 출력(Generated Output)을 결합하기 위한 대화형 접근 방식(Interactive Approach)을 제공한다. 주피터 노트북(Jupyter Notebook)과 관련 도구는 수치 처리와 문서화가 하나의 계산 아티팩트(Computational Artifact) 내부에 공존할 수 있도록 한다. 그러나 재현성을 확보하려면 이전에 누적된 변수(Previously Accumulated Variable)나 수동으로 생성된 출력에 의존하지 않고 초기화된 계산 상태(Clean Computational State)에서 정의된 순서(Defined Order)에 따라 노트북 셀(Notebook Cell)을 실행해야 한다.

쿼토(Quarto) 및 주피터 nbconvert(Jupyter nbconvert)와 같은 도구는 계산 노트북을 자동으로 실행하고 배포 가능한 문서(Distributable Document)로 변환하는 기능을 지원한다. 보고 파이프라인은 통제된 원본 자료(Controlled Source Material)로부터 HTML, PDF 또는 기타 지원되는 문서 형식(Document Format)을 생성할 수 있다. 이러한 메커니즘은 수동 문서 작성(Manual Document Preparation)을 감소시키면서 실행 가능한 분석 절차(Executable Analysis Procedure)와 발행된 기술 문서(Published Technical Documentation) 사이의 직접적인 관계(Direct Relationship)를 확립하는 데 도움이 된다.

보고서 검증(Report Validation)은 발행(Publication) 이전에 필요한 실험 기록이 존재하며 내부적으로 일관되는지를 검증해야 한다. 자동화된 검사(Automated Check)는 누락된 지표(Missing Metric), 유효하지 않은 수치 값(Invalid Numerical Value), 호환되지 않는 데이터셋 버전(Incompatible Dataset Version), 불완전한 학습 실행(Incomplete Training Run), 손상된 아티팩트 참조(Broken Artifact Reference)를 식별할 수 있다. 검증 절차(Validation Procedure)는 보고서에 포함된 표(Reported Table)와 수치 요약(Numerical Summary)이 기반 실험 기록 및 사전에 정의된 계산 방법(Predefined Calculation Method)과 일치하는지도 확인해야 한다.

아티팩트 출처 및 이력(Artifact Provenance)은 보고서에 포함된 자료의 출처(Origin)와 변환 이력(Transformation History)을 기술한다. 보고된 각 결과는 해당 실험, 평가 출력(Evaluation Output), 분석 절차(Analysis Procedure), 원본 아티팩트(Source Artifact)까지 추적 가능해야 한다. 식별자(Identifier), 체크섬(Checksum), 버전 참조(Version Reference)를 통해 출처 및 이력 정보(Provenance Information)를 유지하면 감사 가능성(Auditability)이 강화되며 보고된 연구 결과(Reported Finding)에 의문이 제기되거나 수정이 이루어질 때 체계적인 조사(Systematic Investigation)가 가능해진다.

재현 가능한 보고는 보존된 실험 결과로부터 보고서를 재생성하는 작업(Report Regeneration)과 원래 학습 실험을 재현하는 작업(Training Experiment Reproduction)을 구분해야 한다. 보고서 재생성에는 저장된 지표(Stored Metric), 예측 결과(Prediction), 메타데이터, 분석 코드만 필요할 수 있지만 실험 재현(Experimental Reproduction)은 더욱 광범위한 학습 환경(Training Environment)의 재구성을 요구한다. 두 가지 역량을 모두 보존하면 보고서를 개정할 때마다 모델 학습을 반복하지 않고도 더욱 강력한 신뢰성 근거(Evidence of Reliability)를 제공할 수 있다.

지속적 통합 시스템(Continuous Integration System, CI)은 검증된 실험 결과(Validated Experimental Result) 또는 보고 구현이 갱신될 때마다 보고서 생성을 자동화할 수 있다. 자동화된 파이프라인(Automated Pipeline)은 승인된 실험 기록(Approved Experiment Record)을 검색하고 분석 절차를 실행하며 출력을 검증하고 생성된 문서를 지정된 저장 위치(Designated Storage Location)에 발행할 수 있다. 이러한 통합은 수동 보고 작업(Manual Reporting Effort)을 감소시키고 문서가 식별 가능한 실험 상태와 지속적으로 동기화(Synchronization)되도록 보장한다.

산업용 AI 보고(Industrial AI Reporting)는 조직 거버넌스(Organizational Governance), 접근 제어(Access Control), 기밀성(Confidentiality), 승인 절차(Approval Procedure)에 대한 추가적인 고려를 요구한다. 생성된 보고서에는 독점적 모델 사양(Proprietary Model Specification), 민감한 데이터셋 정보(Sensitive Dataset Information), 운영 성능 측정값(Operational Performance Measurement)이 포함될 수 있다. 따라서 보고 파이프라인은 권한이 부여된 기술 검토(Authorized Technical Review)에 충분한 근거를 보존하면서 적절한 정보 필터링(Information Filtering), 접근 제한(Access Restriction), 발행 제어(Publication Control)를 구현해야 한다.

장기적인 보고서 보존(Long-term Report Preservation)은 발행된 문서와 해당 문서를 재생성하는 데 필요한 자료를 모두 유지해야 한다. 실험 메타데이터(Experimental Metadata), 지표 파일(Metric File), 분석 스크립트(Analysis Script), 보고서 템플릿, 의존성 잠금 파일(Dependency Lock File), 관련 아티팩트 참조는 정의된 보존 정책(Retention Policy)에 따라 아카이빙(Archiving)되어야 한다. 발행된 문서는 무결성 검증(Integrity Verification)과 과거 버전 비교(Historical Comparison)를 지원하기 위해 체크섬 및 릴리스 식별자(Release Identifier)와 연결될 수도 있다.

보고서 생성의 재현성은 통제된 조건(Controlled Condition)에서 반복적인 실행(Repeated Execution)을 통해 평가되어야 한다. 동일한 입력 기록(Input Record)과 보고 구성을 사용할 경우 수치 결과와 문서 내용(Document Content)은 동등하게 유지되어야 한다. 정확한 바이너리 동등성(Exact Binary Equivalence)을 확보하려면 타임스탬프(Timestamp), 문서 메타데이터(Document Metadata), 글꼴, 렌더링 도구(Rendering Tool)에 대한 추가적인 제어가 필요할 수 있다. 반면 많은 엔지니어링 및 과학적 보고 요구사항(Scientific Reporting Requirement)에서는 의미적 동등성(Semantic Equivalence)만으로도 충분할 수 있다.

견고한 프레임워크 기반 AI 워크플로우(Robust Framework-based AI Workflow)는 재현 가능한 보고서 생성을 실험 개발(Experimental Development)의 최종 근거 생성 단계(Final Evidence-producing Stage)로 취급한다. 자동화된 보고(Automated Reporting)를 난수 시드 제어(Random Seed Control), 결정론적 학습(Deterministic Training), 환경 고정, 데이터 버전 관리(Data Versioning), 깃 기반 코드 관리(Git-based Code Management), 구성 기반 실행(Config-driven Execution)과 통합함으로써 종단 간 재현성 프레임워크(End-to-End Reproducibility Framework)를 확립할 수 있다. 이러한 통합은 실험 문서화(Experimental Documentation)를 신뢰할 수 있고 투명하며 감사 가능한 AI 개발 기록(Auditable Record of AI Development)으로 전환한다.
