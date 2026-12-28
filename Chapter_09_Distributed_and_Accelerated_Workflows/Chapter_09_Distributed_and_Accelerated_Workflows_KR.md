**Volume 16. Framework Based Workflows**

# 09. Distributed and Accelerated Workflows

## 09.00 Single GPU vs Multi GPU vs Multi Node

![](images/image1.png){width="7.268055555555556in" height="7.268055555555556in"}

단일 GPU 학습(Single-GPU Training)에서 다중 GPU 학습(Multi-GPU Training) 및 다중 노드 학습(Multi-Node Training)으로의 전환은 현대 인공지능 워크플로(Artificial Intelligence Workflow)의 연산 아키텍처(Computational Architecture)에서 근본적인 발전을 의미한다. 모델 복잡도(Model Complexity), 데이터셋 크기(Dataset Size), 연산 요구사항(Computational Requirements)이 증가함에 따라 학습 시스템은 개별 가속기(Accelerator)의 한계를 넘어 확장되어야 한다. 각 구성은 성능, 메모리 용량, 통신 오버헤드(Communication Overhead), 확장성(Scalability), 운영 복잡도(Operational Complexity) 측면에서 서로 다른 절충점(Trade-off)을 가진다.

단일 GPU 학습(Single-GPU Training)은 딥러닝 개발(Deep Learning Development)을 위한 가장 단순하고 접근성이 높은 구성이다. 전체 모델, 입력 배치(Input Batch), 중간 활성화 값(Intermediate Activation), 기울기(Gradient), 최적화기 상태(Optimizer State)는 일반적으로 하나의 그래픽 처리 장치(Graphics Processing Unit) 메모리에 유지된다. 순전파(Forward Propagation), 역전파(Backward Propagation), 매개변수 갱신(Parameter Update)이 동일한 장치에서 수행되므로 장치 간 기울기 동기화(Gradient Synchronization)와 분산 프로세스 조정(Distributed Process Coordination)이 필요하지 않다.

단일 GPU 워크플로(Single-GPU Workflow)는 초기 모델 개발, 디버깅(Debugging), 알고리즘 검증(Algorithm Verification), 소규모 실험에서 상당한 이점을 제공한다. 개발자는 분산 실행(Distributed Execution)을 고려하지 않고 텐서 차원(Tensor Dimension), 메모리 사용량(Memory Consumption), 학습 손실(Training Loss), 연산 동작(Computational Behavior)을 직접 검사할 수 있다. TensorFlow, PyTorch, JAX는 모두 단일 장치 실행(Single-Device Execution)을 지원하므로 이후 성능 비교를 위한 효과적인 기준선(Baseline)으로 활용할 수 있다.

단일 GPU 학습의 주요 한계는 개별 장치에서 사용할 수 있는 연산 처리량(Computational Throughput)과 비디오 랜덤 액세스 메모리(Video Random Access Memory, VRAM)가 제한적이라는 점이다. 대규모 신경망(Large Neural Network)은 매개변수, 기울기, 최적화기 상태, 활성화 값을 동시에 저장할 때 메모리 용량을 초과할 수 있다. 혼합 정밀도(Mixed Precision), 기울기 누적(Gradient Accumulation), 활성화 체크포인팅(Activation Checkpointing), 메모리 효율적 최적화기(Memory-Efficient Optimizer)는 추가 GPU 없이 이러한 한계를 부분적으로 완화할 수 있다.

다중 GPU 학습(Multi-GPU Training)은 일반적으로 하나의 워크스테이션(Workstation) 또는 서버(Server) 내부에 있는 여러 그래픽 처리 장치를 활용하여 연산 용량(Computational Capacity)을 확장한다. 이러한 구성은 여러 장치에 학습 연산을 분산하여 처리량을 증가시키거나 더 큰 모델을 수용할 수 있도록 한다. 다중 GPU 실행의 효율성은 병렬화 전략(Parallelization Strategy), GPU 아키텍처(GPU Architecture), 상호 연결 대역폭(Interconnect Bandwidth), 메모리 구성(Memory Configuration), 모델의 연산 특성(Computational Characteristics)에 따라 달라진다.

데이터 병렬화(Data Parallelism)는 다중 GPU 학습에서 널리 채택되는 접근 방식이다. 각 GPU는 모델의 복제본(Replica)을 유지하며 학습 배치(Training Batch)의 서로 다른 부분집합(Subset)을 처리한다. 역전파 과정에서 기울기는 독립적으로 계산된 후 참여 장치 전체에서 동기화된다. 집단 통신 연산(Collective Communication Operation), 특히 전체 축소(All-Reduce) 연산은 동기식 학습(Synchronous Training)에서 모델 복제본들이 일관된 매개변수 갱신을 수행할 수 있도록 한다.

데이터 병렬화를 통해 GPU 수를 증가시키더라도 개별 모델 복제본에서 사용할 수 있는 메모리가 자동으로 증가하는 것은 아니다. 각 장치는 일반적으로 자체 매개변수, 기울기, 최적화기 상태를 저장한다. 모델 병렬화(Model Parallelism)와 매개변수 샤딩(Parameter Sharding)은 모델 구성 요소 또는 학습 상태(Training State)를 여러 장치에 분산함으로써 이러한 한계를 해결하며, 단일 GPU에 수용할 수 없는 신경망의 실행을 가능하게 한다.

다중 GPU 시스템 내부의 통신 인프라(Communication Infrastructure)는 학습 효율성(Training Efficiency)에 상당한 영향을 미친다. PCI Express는 일반적인 통신 인터페이스(Communication Interface)를 제공하며, NVLink와 NVSwitch 같은 기술은 지원되는 하드웨어 구성에서 더 높은 대역폭(Bandwidth)을 제공할 수 있다. 통신 집약적 워크로드(Communication-Intensive Workload)는 효율적인 상호 연결 기술의 이점을 얻으며, 특히 대규모 기울기 텐서(Gradient Tensor)나 중간 활성화 값이 가속기 사이에서 빈번하게 이동해야 하는 경우 더욱 중요하다.

다중 노드 학습(Multi-Node Training)은 하나 이상의 GPU를 포함하는 여러 상호 연결된 컴퓨터에 걸쳐 분산 실행을 확장한다. 노드(Node)는 일반적으로 프로세서(Processor), 시스템 메모리(System Memory), 가속기(Accelerator), 저장장치 인터페이스(Storage Interface), 네트워크 자원(Networking Resource)을 포함한다. 분산 프로세스(Distributed Process)는 통신 백엔드(Communication Backend)를 통해 협력하여 공동 학습 워크로드(Shared Training Workload)를 실행하며, 단일 서버의 물리적 경계를 넘어 연산 및 메모리 자원을 확장할 수 있도록 한다.

단일 노드 다중 GPU 구성(Single-Node Multi-GPU Configuration)과 달리 다중 노드 학습은 네트워크 성능(Network Performance)과 인프라 신뢰성(Infrastructure Reliability)에 크게 의존한다. 고속 이더넷(High-Speed Ethernet), InfiniBand, 원격 직접 메모리 접근(Remote Direct Memory Access, RDMA)은 통신 지연 시간(Communication Latency)을 줄이고 데이터 전송 효율성(Data Transfer Efficiency)을 향상시킬 수 있다. 불충분한 네트워크 대역폭, 네트워크 혼잡(Network Congestion), 노드 간 불균일한 성능은 연산 자원을 추가함으로써 얻을 수 있는 이점을 크게 감소시킬 수 있다.

현대 딥러닝 프레임워크(Deep Learning Framework)는 분산 실행을 위한 특화된 메커니즘(Mechanism)을 제공한다. TensorFlow는 여러 장치와 작업자(Worker)에 걸쳐 모델 복제본을 조정하기 위한 분산 전략(Distribution Strategy)을 제공한다. PyTorch는 동기화된 기울기 계산을 위한 분산 데이터 병렬화(DistributedDataParallel, DDP)를 제공하며, JAX는 장치 매핑(Device Mapping)과 명시적 배열 샤딩(Explicit Array Sharding)을 통해 병렬 실행(Parallel Execution)을 지원한다. 이러한 메커니즘은 분산 연산(Distributed Computation)을 프레임워크 기반 학습 워크플로(Framework-Based Training Workflow)에 통합한다.

서로 다른 연산 구성 사이에서 전환할 때 배치 크기 관리(Batch Size Management)는 점점 더 중요해진다. 일반적인 데이터 병렬 학습(Data-Parallel Training)에서 전역 배치 크기(Global Batch Size)는 장치별 배치 크기(Per-Device Batch Size), 참여하는 모델 복제본의 수, 기울기 누적 단계(Gradient Accumulation Step)에 의해 결정된다. 전역 배치 크기의 증가는 최적화 동역학(Optimization Dynamics)을 변화시킬 수 있으므로 학습률(Learning Rate), 웜업 스케줄(Warmup Schedule), 학습 기간(Training Duration)을 신중하게 조정해야 한다.

분산 학습(Distributed Training)은 데이터셋 관리(Dataset Management)에 대한 추가적인 요구사항도 도입한다. 의도하지 않은 데이터 중복(Data Duplication)을 방지하고 균형 잡힌 연산 워크로드를 유지하려면 학습 샘플(Training Sample)을 여러 작업자에 적절하게 분할해야 한다. 분산 샘플링(Distributed Sampling), 병렬 데이터 로딩(Parallel Data Loading), 캐싱(Caching), 사전 가져오기(Prefetching)는 가속기에 충분한 입력 데이터가 공급되도록 한다. 부적절하게 설계된 입력 파이프라인(Input Pipeline)은 상당한 연산 용량을 확보하고 있음에도 불구하고 고가의 GPU를 유휴 상태(Idle State)로 만들 수 있다.

확장성(Scalability)은 일반적으로 학습 처리량(Training Throughput), 실행 시간(Execution Time), 가속비(Speedup), 병렬 효율성(Parallel Efficiency)을 통해 평가된다. 이상적인 선형 확장(Linear Scaling)은 비교 가능한 워크로드에서 연산 자원을 두 배로 증가시켰을 때 처리량도 두 배로 증가하는 경우를 의미한다. 실제 시스템에서는 통신 오버헤드, 동기화 지연(Synchronization Delay), 입력 파이프라인의 한계, 효과적으로 병렬화할 수 없는 순차 연산(Sequential Operation)으로 인해 완벽한 확장성을 달성하기 어렵다.

강한 확장성(Strong Scaling)은 고정된 워크로드를 추가 연산 자원에 분산할 때 학습 실행 시간이 얼마나 감소하는지를 측정한다. 약한 확장성(Weak Scaling)은 사용 가능한 자원에 비례하여 워크로드가 증가할 때 실행 시간이 대략 일정하게 유지되는지를 평가한다. 두 접근 방식은 분산 학습 동작(Distributed Training Behavior)에 대한 중요한 통찰력을 제공하지만, 모델 수렴(Model Convergence)과 최종 평가 품질(Final Evaluation Quality)도 함께 고려해야 한다.

다중 노드 환경에서는 운영 복잡도(Operational Complexity)가 상당히 증가한다. 엔지니어는 프로세스 초기화(Process Initialization), 장치 할당(Device Assignment), 작업자 순위(Worker Rank), 통신 그룹(Communication Group), 체크포인트 저장(Checkpoint Storage), 장애 복구(Failure Recovery)를 조정해야 한다. 재현 가능한 실행(Reproducible Execution)을 위해서는 일관된 소프트웨어 환경(Software Environment), 프레임워크 버전(Framework Version), 데이터셋 구성(Dataset Configuration), 실험 매개변수(Experiment Parameter)가 필요하다. 특히 모델 매개변수와 최적화기 상태가 여러 작업자에 분할되는 경우 분산 체크포인팅(Distributed Checkpointing)이 중요해진다.

자원 활용률(Resource Utilization)과 연산 비용(Computational Cost)은 적절한 학습 구성을 선택하는 기준이 되어야 한다. 단일 GPU는 경량 모델(Lightweight Model)과 신속한 실험(Rapid Experimentation)에 충분할 수 있으며, 다중 GPU 시스템은 연산 집약적 학습(Computationally Intensive Training)을 가속할 수 있다. 다중 노드 인프라(Multi-Node Infrastructure)는 모델 크기, 데이터셋 규모, 학습 완료 기한(Training Deadline)이 단일 서버의 처리 능력을 초과할 때 중요한 가치를 제공한다. 추가적인 하드웨어가 반드시 더 높은 비용 효율성(Cost Efficiency)을 보장하는 것은 아니다.

효과적인 분산 및 가속 워크플로(Distributed and Accelerated Workflow)는 검증된 단일 GPU 기준선(Single-GPU Baseline)에서 시작하여 다중 GPU 및 다중 노드 구성으로 점진적으로 확장된다. GPU 활용률(GPU Utilization), 메모리 사용량(Memory Consumption), 통신 오버헤드(Communication Overhead), 학습 수렴(Training Convergence)에 대한 프로파일링(Profiling)은 엔지니어가 실질적인 확장 기회(Scaling Opportunity)를 식별할 수 있도록 한다. 궁극적인 목적은 단순히 참여하는 가속기의 수를 최대화하는 것이 아니라 신뢰성(Reliability), 재현성(Reproducibility), 연산 효율성(Computational Efficiency)을 갖춘 학습을 구현하는 것이다.

## 09.01 TensorFlow Distributed Strategy [w/Code]

![](images/image2.png){width="7.268055555555556in" height="7.268055555555556in"}

TensorFlow 분산 전략(TensorFlow Distributed Strategy)은 여러 처리 장치(Processing Device)와 상호 연결된 컴퓨팅 노드(Computing Node)에 머신러닝 연산(Machine Learning Computation)을 분산하도록 설계된 프레임워크 수준의 추상화(Framework-Level Abstraction)이다. TensorFlow는 tf.distribute API를 통해 개발자가 모델 아키텍처(Model Architecture)와 학습 로직(Training Logic)의 변경을 최소화하면서 기존 학습 워크플로(Training Workflow)를 단일 장치 실행(Single-Device Execution)에서 다중 GPU(Multi-GPU), 다중 작업자(Multi-Worker), 특수 가속기(Specialized Accelerator) 환경으로 확장할 수 있도록 한다.

TensorFlow 분산 전략의 근본적인 목적은 모델 개발(Model Development)을 기반 연산 인프라(Computational Infrastructure)로부터 분리하는 것이다. 개발자는 익숙한 TensorFlow 및 Keras 인터페이스(Interface)를 사용하여 신경망 아키텍처(Neural Network Architecture), 손실 함수(Loss Function), 최적화기(Optimizer), 평가 지표(Evaluation Metric)를 정의한다. 분산 전략은 장치 배치(Device Placement), 변수 복제(Variable Replication), 연산 조정(Computational Coordination), 참여 처리 장치 간 통신(Communication)을 관리한다.

TensorFlow는 다양한 하드웨어 구성(Hardware Configuration)과 연산 요구사항(Computational Requirements)을 충족하기 위한 여러 분산 전략을 지원한다. 여기에는 OneDeviceStrategy, MirroredStrategy, MultiWorkerMirroredStrategy, CentralStorageStrategy, ParameterServerStrategy, TPUStrategy가 포함된다. 각 전략은 사용 가능한 자원에 모델 변수(Model Variable), 학습 데이터(Training Data), 기울기 연산(Gradient Computation), 매개변수 갱신(Parameter Update)을 분산하는 서로 다른 접근 방식을 제공한다.

단일 장치 전략(OneDeviceStrategy)은 지정된 CPU 또는 GPU에서 학습 연산(Training Operation)을 실행하기 위한 간단한 메커니즘(Mechanism)을 제공한다. 여러 장치에 연산을 분산하지는 않지만, 분산 호환 학습 워크플로(Distribution-Compatible Training Workflow)를 개발하고 검증하기 위한 일관된 프로그래밍 인터페이스(Programming Interface)를 제공한다. 개발자는 더욱 복잡한 분산 구성(Distributed Configuration)으로 전환하기 전에 이 전략을 기준선(Baseline)으로 활용할 수 있다.

미러링 전략(MirroredStrategy)은 주로 단일 컴퓨팅 노드 내부의 여러 GPU에서 동기식 데이터 병렬 학습(Synchronous Data-Parallel Training)을 수행하도록 설계되었다. 각 참여 GPU는 모델 변수의 복제본(Replica)을 유지하고 전역 학습 배치(Global Training Batch)의 일부를 독립적으로 처리한다. 역전파(Backward Propagation) 과정에서 기울기는 여러 복제본에 걸쳐 집계되며, 이를 통해 학습 전반에서 일관된 모델 상태(Model State)를 유지하는 동기화된 매개변수 갱신(Synchronized Parameter Update)이 가능해진다.

미러링 전략의 변수 복제 메커니즘(Variable Replication Mechanism)은 미러링 변수(MirroredVariable)라고 알려진 분산 변수(Distributed Variable)를 기반으로 한다. 이러한 변수는 참여 장치 전체에 대응하는 복사본을 유지하면서 통합 프로그래밍 인터페이스(Unified Programming Interface)를 제공한다. TensorFlow는 변수 초기화(Variable Initialization), 동기화(Synchronization), 갱신(Update)을 조정하여 개발자가 개별 GPU 메모리 위치(Memory Location)나 매개변수 일관성(Parameter Consistency)을 수동으로 관리해야 하는 부담을 줄인다.

미러링 전략에서 기울기 동기화(Gradient Synchronization)는 일반적으로 전체 축소(All-Reduce)와 같은 집단 통신 연산(Collective Communication Operation)을 통해 구현된다. 지원되는 NVIDIA GPU 구성에서 TensorFlow는 통신을 가속하기 위해 NVIDIA 집단 통신 라이브러리(NVIDIA Collective Communications Library, NCCL)를 활용할 수 있다. 효율적인 기울기 집계(Gradient Aggregation)는 동기화 오버헤드(Synchronization Overhead)를 감소시키고 연산 처리량(Computational Throughput)을 향상시키며, 특히 고대역폭 GPU 상호 연결(High-Bandwidth GPU Interconnect)을 사용할 수 있는 환경에서 효과적이다.

다중 작업자 미러링 전략(MultiWorkerMirroredStrategy)은 동기식 데이터 병렬 학습을 여러 상호 연결된 컴퓨팅 노드로 확장한다. 각 작업자(Worker)는 사용 가능한 장치에서 모델 복제본을 실행하고 전체 클러스터(Cluster)에 걸친 집단 기울기 동기화(Collective Gradient Synchronization)에 참여한다. 이러한 전략은 동기화된 모델 매개변수 갱신을 유지하면서 학습 워크로드(Training Workload)를 단일 서버의 연산 한계 이상으로 확장할 수 있도록 한다.

다중 작업자 실행(Multi-Worker Execution)에는 참여 작업자와 각각의 역할을 식별하는 일관된 클러스터 구성(Cluster Configuration)이 필요하다. TensorFlow는 일반적으로 TF_CONFIG 환경 변수(Environment Variable)를 사용하여 클러스터 구성원(Cluster Membership), 네트워크 주소(Network Address), 작업 유형(Task Type), 작업 인덱스(Task Index)를 정의한다. 안정적인 통신(Reliable Communication)과 조정된 실행(Coordinated Execution)을 확립하려면 각 작업자가 분산 전략을 초기화하기 전에 적절한 구성 정보를 제공받아야 한다.

매개변수 서버 전략(ParameterServerStrategy)은 매개변수 서버(Parameter Server)가 모델 변수를 유지하고 작업자가 학습 연산을 수행하는 분산 아키텍처(Distributed Architecture)를 구현한다. 일반적인 동기식 미러링 학습(Synchronous Mirrored Training)과 달리, 이 전략은 조정된 작업자 실행을 통해 비동기식 매개변수 갱신(Asynchronous Parameter Update)을 지원한다. 특히 대규모 임베딩 테이블(Large-Scale Embedding Table), 이기종 연산 자원(Heterogeneous Computational Resource), 특수 매개변수 저장 요구사항(Parameter Storage Requirement)이 포함된 대규모 워크로드에 유용할 수 있다.

중앙 저장 전략(CentralStorageStrategy)은 변수를 중앙 장치(Central Device)에 유지하면서 사용 가능한 처리 장치에 연산을 분산하는 또 다른 분산 모델(Distribution Model)을 제공한다. 이러한 접근 방식은 모든 가속기에 완전한 변수 복제본을 유지해야 하는 필요성을 줄인다. 그러나 연산 장치와 중앙 집중식 변수 저장소(Centralized Variable Storage) 사이에서 빈번하게 발생하는 통신은 대역폭 제한(Bandwidth Limitation)을 초래하고 확장성(Scalability)을 제한할 수 있다.

TPU 전략(TPUStrategy)은 TensorFlow 학습 워크플로에서 머신러닝 연산을 위해 설계된 특수 가속기인 텐서 처리 장치(Tensor Processing Unit, TPU)를 활용할 수 있도록 한다. TensorFlow는 TPU 초기화(TPU Initialization), 모델 복제(Model Replication), 분산 실행(Distributed Execution), 집단 통신(Collective Communication)을 조정한다. 효과적인 TPU 활용을 위해서는 일반적으로 호환 가능한 연산(Compatible Operation), 적절한 텐서 차원(Tensor Dimension), 효율적인 입력 파이프라인(Input Pipeline), 적합한 배치 크기 구성(Batch Size Configuration)이 필요하다.

strategy.scope() 컨텍스트(Context)는 TensorFlow 분산 프로그래밍(Distributed Programming)의 핵심 구성 요소이다. TensorFlow가 선택된 분산 전략을 적용하도록 보장하기 위해 모델 변수, 최적화기 및 기타 상태 유지형 학습 객체(Stateful Training Object)는 일반적으로 이 컨텍스트 내부에서 생성된다. 적절한 전략 범위(Strategy Scope) 외부에서 생성된 객체에는 필요한 분산 변수 배치(Distributed Variable Placement)와 동기화 동작(Synchronization Behavior)이 적용되지 않을 수 있다.

Keras는 표준 모델 컴파일(Model Compilation) 및 학습 인터페이스(Training Interface)를 통해 TensorFlow 분산 전략과의 고수준 통합(High-Level Integration)을 제공한다. 개발자는 전략 범위 내부에서 모델을 구성하고 컴파일한 후 model.fit()을 사용하여 학습을 실행할 수 있다. TensorFlow는 복제본 실행(Replica Execution), 기울기 집계(Gradient Aggregation), 분산 평가 지표 갱신(Distributed Metric Update), 최적화기 조정(Optimizer Coordination)을 관리하여 기존 Keras 워크플로를 비교적 제한적인 수정만으로 확장할 수 있도록 한다.

사용자 정의 학습 루프(Custom Training Loop)는 분산 워크로드에서 특수한 최적화 절차(Optimization Procedure)나 비전형적인 모델 아키텍처(Unconventional Model Architecture)가 필요한 경우 더 높은 유연성(Flexibility)을 제공한다. TensorFlow는 참여 장치 전체에서 복제본 수준의 학습 함수(Replica-Level Training Function)를 실행하기 위한 strategy.run()과 분산 결과(Distributed Result)를 집계하기 위한 strategy.reduce()를 제공한다. 개발자는 이러한 워크플로에서 손실 정규화(Loss Normalization), 기울기 계산(Gradient Computation), 평가 지표 집계(Metric Aggregation), 동기화 의미 체계(Synchronization Semantics)를 신중하게 관리해야 한다.

전역 배치 크기 관리(Global Batch Size Management)는 분산 TensorFlow 학습에서 특히 중요하다. 동기식 데이터 병렬 실행(Synchronous Data-Parallel Execution)에서 전역 배치 크기는 하나의 학습 단계(Training Step) 동안 모든 참여 복제본이 처리하는 전체 샘플 수에 해당한다. 예를 들어, 네 개의 GPU가 각각 32개의 샘플을 처리하면 추가적인 기울기 누적(Gradient Accumulation)이 없다는 가정하에 전역 배치 크기는 128이 된다.

학습 연산이 여러 복제본에 분산되는 경우 손실 계산(Loss Computation)은 일관된 수학적 스케일링(Mathematical Scaling)을 유지해야 한다. TensorFlow는 전역 배치 크기에 따라 개별 샘플의 손실(Per-Example Loss)을 정규화하기 위한 tf.nn.compute_average_loss()와 같은 유틸리티(Utility)를 제공한다. 잘못된 손실 정규화는 의도하지 않은 기울기 크기(Gradient Magnitude), 불안정한 최적화 동작(Optimization Behavior), 단일 장치 실행과 분산 실행 사이의 불일치한 결과를 초래할 수 있다.

분산 입력 파이프라인(Distributed Input Pipeline)은 높은 가속기 활용률(Accelerator Utilization)을 유지하는 데 필수적이다. TensorFlow는 데이터셋 분할(Dataset Partitioning), 배치 구성(Batching), 사전 가져오기(Prefetching), 병렬 전처리(Parallel Preprocessing)를 조정하기 위해 tf.data API를 분산 전략과 통합한다. 효율적인 입력 파이프라인은 참여 복제본이 과도한 대기 없이 충분한 학습 데이터를 공급받도록 보장하여 유휴 시간(Idle Time)을 줄이고 전체 연산 처리량을 향상시킨다.

자동 데이터셋 샤딩(Automatic Dataset Sharding)은 TensorFlow가 분산 환경에서 여러 작업자에 걸쳐 입력 데이터를 분할할 수 있도록 한다. 데이터셋 구조(Dataset Structure)와 선택된 샤딩 정책(Sharding Policy)에 따라 TensorFlow는 입력 파일(Input File) 또는 개별 데이터 요소(Data Element)를 참여 작업자 사이에 분산할 수 있다. 적절한 샤딩은 의도하지 않은 샘플 중복(Sample Duplication)을 방지하고 연산 워크로드의 균형을 유지하며 학습 과정의 통계적 무결성(Statistical Integrity)을 보존한다.

혼합 정밀도 학습(Mixed Precision Training)은 낮은 정밀도의 산술 연산(Lower-Precision Arithmetic)과 수치적 안정성(Numerical Stability)이 필요한 부분에서의 높은 정밀도 연산(Higher-Precision Operation)을 결합하여 분산 TensorFlow 워크플로를 더욱 가속할 수 있다. 지원되는 GPU와 TPU는 메모리 사용량 감소와 연산 처리량 증가의 이점을 얻을 수 있다. 안정적인 기울기 계산과 신뢰할 수 있는 모델 수렴(Model Convergence)을 유지하려면 혼합 정밀도 정책(Mixed Precision Policy)과 손실 스케일링 메커니즘(Loss Scaling Mechanism)을 적절하게 구성해야 한다.

기울기 누적(Gradient Accumulation)은 장치 메모리 사용량을 비례적으로 증가시키지 않고 유효 배치 크기(Effective Batch Size)를 확대하기 위한 추가적인 메커니즘을 제공한다. 최적화기 갱신(Optimizer Update)이 수행되기 전에 여러 개의 작은 배치에서 계산된 기울기를 누적한다. 분산 학습과 결합하는 경우 통신을 명시적으로 지연시키면 기울기 누적을 통해 동기화 빈도(Synchronization Frequency)를 줄일 수 있다. 다만 구현 과정에서 올바른 기울기 스케일링(Gradient Scaling)과 갱신 의미 체계(Update Semantics)를 유지해야 한다.

분산 체크포인팅(Distributed Checkpointing)과 실험 추적(Experiment Tracking)은 신뢰할 수 있는 학습 운영(Training Operation)을 위해 필수적이다. TensorFlow와 Keras는 모델 매개변수(Model Parameter), 최적화기 상태(Optimizer State), 학습 진행 상태(Training Progress), 구성 정보(Configuration Information)를 보존하기 위한 메커니즘을 제공한다. 다중 작업자 환경에서는 충돌하는 쓰기 작업(Conflicting Write Operation)을 방지하고 학습 중단(Training Interruption), 하드웨어 장애(Hardware Failure), 인프라 변경(Infrastructure Change) 이후에도 일관되게 학습을 재개할 수 있도록 조정된 체크포인트 관리(Coordinated Checkpoint Management)가 필요하다.

성능 평가(Performance Evaluation)는 분산 실행을 검증된 단일 장치 기준선(Single-Device Baseline)과 비교해야 한다. 관련 측정 항목에는 초당 처리 샘플 수(Samples per Second), 학습 단계 소요 시간(Training Step Duration), GPU 활용률(GPU Utilization), 메모리 사용량(Memory Consumption), 통신 오버헤드(Communication Overhead), 목표 모델 품질(Target Model Quality)을 달성하는 데 필요한 시간이 포함된다. TensorBoard 프로파일러(TensorBoard Profiler)는 입력 파이프라인 병목 현상(Input Pipeline Bottleneck), 비효율적인 장치 연산(Inefficient Device Operation), 동기화 지연(Synchronization Delay)을 식별하기 위한 도구를 제공한다.

효과적인 TensorFlow 분산 워크플로(TensorFlow Distributed Workflow)는 검증된 단일 장치 구현(Single-Device Implementation)에서 시작하여 연산 요구사항에 따라 다중 GPU 또는 다중 작업자 실행을 점진적으로 도입한다. 분산 전략 선택(Distribution Strategy Selection)은 모델 아키텍처, 메모리 제약(Memory Constraint), 통신 인프라(Communication Infrastructure), 수렴 동작(Convergence Behavior), 운영 비용(Operational Cost)을 반영해야 한다. 궁극적인 목적은 불필요한 분산 시스템 복잡도(Distributed System Complexity)를 도입하지 않으면서 확장성(Scalability), 재현성(Reproducibility), 효율성(Efficiency)을 갖춘 학습을 구현하는 것이다.

## 09.02 PyTorch DDP Workflow [w/Code]

![](images/image3.png){width="7.268055555555556in" height="7.268055555555556in"}

PyTorch 분산 데이터 병렬화(DistributedDataParallel, DDP)는 여러 GPU와 상호 연결된 컴퓨팅 노드(Computing Node)에서 딥러닝 워크로드(Deep Learning Workload)를 가속하도록 설계된 분산 학습 메커니즘(Distributed Training Mechanism)이다. 동기식 데이터 병렬화(Synchronous Data Parallelism)를 통해 기존 PyTorch 학습 워크플로(Training Workflow)를 확장하며, 여러 프로세스가 독립적으로 모델 연산을 실행하면서 조정된 기울기 동기화(Gradient Synchronization)를 통해 일관된 모델 매개변수(Model Parameter)를 유지할 수 있도록 한다.

분산 데이터 병렬화(DistributedDataParallel)의 기본 아키텍처(Architecture)는 다중 프로세스 실행 모델(Multi-Process Execution Model)을 기반으로 한다. 일반적인 GPU 구성에서 각 학습 프로세스(Training Process)는 전용 GPU에 할당되며 신경망(Neural Network)의 독립적인 복제본(Replica)을 유지한다. 이러한 접근 방식은 단일 프로세스에서 여러 장치를 관리하는 데 발생하는 조정 오버헤드(Coordination Overhead)를 줄이고 사용 가능한 연산 자원(Computational Resource)을 효율적으로 활용할 수 있도록 한다.

분산 데이터 병렬화는 실행 아키텍처(Execution Architecture) 측면에서 기존 PyTorch 데이터 병렬화(DataParallel) 메커니즘과 차이가 있다. 데이터 병렬화는 일반적으로 여러 스레드(Thread)를 사용하는 단일 프로세스를 통해 입력 데이터를 분산하고 연산 결과를 수집한다. 반면 DDP는 독립적인 프로세스를 사용하여 Python 전역 인터프리터 잠금(Global Interpreter Lock, GIL)의 경합(Contention)을 줄이고 일반적인 분산 실행에서 주 GPU(Primary GPU)에 집중되는 중앙집중식 기울기 집계(Centralized Gradient Aggregation)를 방지한다.

torch.distributed 패키지(Package)는 DDP 워크플로에 필요한 기반 통신 인프라(Communication Infrastructure)를 제공한다. 이를 통해 프로세스는 통신 그룹(Communication Group)을 구성하고, 텐서(Tensor)를 교환하며, 연산 상태(Computational State)를 동기화하고, 집단 통신 연산(Collective Communication Operation)을 실행할 수 있다. 분산 데이터 병렬화는 이러한 인프라를 기반으로 분산 기울기 동기화(Distributed Gradient Synchronization)를 PyTorch 자동 미분 시스템(Automatic Differentiation System)에 직접 통합한다.

분산 학습 프로세스(Distributed Training Process)는 전역 순위(Rank), 지역 순위(Local Rank), 전체 프로세스 수(World Size) 매개변수를 통해 식별된다. 전역 순위는 참여 프로세스의 고유한 전역 식별자(Global Identifier)를 나타내며, 지역 순위는 특정 컴퓨팅 노드 내부에서 해당 프로세스의 위치를 식별한다. 전체 프로세스 수는 참여하는 모든 프로세스의 수를 지정한다. 이러한 매개변수는 일관된 장치 할당(Device Assignment), 통신 조정(Communication Coordination), 분산 워크로드 관리(Distributed Workload Management)를 가능하게 한다.

프로세스 그룹 초기화(Process Group Initialization)는 PyTorch 분산 학습 환경(Distributed Training Environment)을 구축하기 위한 필수 단계이다. torch.distributed.init_process_group() 함수(Function)는 선택된 통신 백엔드(Communication Backend)를 사용하여 참여 프로세스 사이의 통신을 초기화한다. 초기화에는 프로세스 순위(Process Rank), 전체 프로세스 수, 작업자들이 서로를 발견할 수 있도록 하는 랑데부 매개변수(Rendezvous Parameter)를 포함한 일관된 구성 정보(Configuration Information)가 필요하다.

PyTorch는 설치 구성과 하드웨어 환경(Hardware Environment)에 따라 NCCL, Gloo, MPI를 포함한 여러 분산 실행용 통신 백엔드를 지원한다. NCCL은 최적화된 집단 통신 연산(Optimized Collective Communication Operation)을 제공하므로 NVIDIA GPU 기반 학습에서 일반적으로 선호된다. Gloo는 CPU 기반 통신(CPU-Based Communication)에 자주 사용되며, MPI는 특수한 고성능 컴퓨팅 환경(High-Performance Computing Environment)을 지원할 수 있다.

torchrun 유틸리티(Utility)는 분산 PyTorch 학습 프로세스를 시작하기 위한 표준화된 메커니즘(Standardized Mechanism)을 제공한다. 프로세스 생성(Process Creation)을 관리하고 RANK, LOCAL_RANK, WORLD_SIZE를 포함하여 분산 초기화(Distributed Initialization)에 필요한 환경 변수(Environment Variable)를 제공한다. 개발자는 실행 매개변수(Launch Parameter)와 랑데부 설정(Rendezvous Setting)을 조정하여 단일 노드(Single-Node) 및 다중 노드(Multi-Node) 구성에서 동일한 학습 스크립트(Training Script)를 사용할 수 있다.

올바른 장치 할당(Device Assignment)은 각 분산 학습 프로세스가 지정된 가속기(Accelerator)에서 연산을 수행하도록 보장한다. 일반적인 GPU 기반 DDP 워크플로에서 각 프로세스는 지역 순위에 따라 CUDA 장치(CUDA Device)를 선택한다. 메모리 충돌(Memory Conflict)과 장치 불일치 오류(Device Mismatch Error)를 방지하려면 모델, 입력 텐서(Input Tensor), 목표 텐서(Target Tensor), 관련 연산 상태를 서로 호환되는 장치에 배치해야 한다.

모델 초기화(Model Initialization)는 표준 PyTorch nn.Module 개발 워크플로를 따른다. 신경망을 구성하고 지정된 GPU로 전송한 후 torch.nn.parallel.DistributedDataParallel을 사용하여 모델을 래핑(Wrapping)한다. 이 래퍼(Wrapper)는 기본 설정에서 초기화 과정의 모델 상태 동기화(Model State Synchronization)를 조정하고, 역전파(Backward Propagation) 과정에서 자동 기울기 통신(Automatic Gradient Communication)을 가능하게 하는 메커니즘을 등록한다.

분산 데이터 병렬화는 기울기 동기화를 PyTorch 자동 미분 메커니즘(Autograd Mechanism)과 통합한다. 역전파 과정에서 각 모델 복제본의 기울기는 독립적으로 계산된다. DDP는 기울기가 계산되는 시점에 자동으로 집단 통신을 시작하고 분산 프로세스 전체의 기울기 정보를 집계한다. 이를 통해 동기식 학습(Synchronous Training)에서 이후 최적화기 갱신(Optimizer Update)이 일관된 모델 매개변수를 유지하도록 한다.

기울기 집계(Gradient Aggregation)는 일반적으로 분산 프로세스 전체의 기울기를 결합하는 전체 축소(All-Reduce) 연산을 통해 수행된다. DDP는 기울기를 통신 버킷(Communication Bucket)으로 구성하여 여러 기울기 텐서(Gradient Tensor)를 집단적으로 전송할 수 있도록 한다. 이러한 메커니즘은 통신 오버헤드(Communication Overhead)를 감소시키고 통신과 역전파 연산(Backward Computation)의 중첩(Overlap)을 가능하게 한다. 모델 아키텍처와 실행 순서(Execution Order)가 효과적인 중첩을 허용하는 경우 분산 학습 효율성(Distributed Training Efficiency)이 향상된다.

분산 샘플러(DistributedSampler)는 여러 DDP 프로세스에 걸쳐 학습 데이터셋(Training Dataset)을 분할하는 데 중요한 역할을 수행한다. 각 프로세스는 전체 데이터셋을 독립적으로 처리하는 대신 데이터셋 인덱스(Dataset Index)의 적절한 부분집합(Subset)을 할당받는다. 구성에 따라 분산 샘플러는 균형 잡힌 워크로드(Balanced Workload)를 유지하고 프로세스 간 학습 반복 횟수(Training Iteration Count)를 일치시키기 위해 패딩(Padding)을 추가하거나 남은 샘플을 제외할 수 있다.

데이터셋 셔플링(Dataset Shuffling)이 활성화된 경우 각 학습 에포크(Training Epoch)가 시작될 때 DistributedSampler의 set_epoch() 메서드(Method)를 호출해야 한다. 이러한 연산은 프로세스 간 조정된 데이터 분할(Coordinated Data Partitioning)을 유지하면서 연속적인 에포크마다 서로 다른 샘플 순서(Sample Ordering)를 생성하도록 보장한다. 이 단계를 생략하면 반복적인 샘플링 패턴(Sampling Pattern)이 발생하고 학습 데이터 무작위화(Training Data Randomization)의 효과가 감소할 수 있다.

분산 데이터 병렬화를 사용할 때 기존 PyTorch 학습 루프(Training Loop)는 대부분 변경되지 않는다. 각 프로세스는 지역 배치(Local Batch)를 로딩하고, 순전파(Forward Propagation)를 실행하며, 손실(Loss)을 계산하고, 역전파를 수행한 후 최적화기를 통해 모델 매개변수를 갱신한다. 기울기 동기화는 DDP에 의해 자동으로 처리되므로 개발자가 표준 동기식 최적화(Synchronous Optimization)를 위한 집단 통신을 수동으로 구현할 필요가 없다.

전역 배치 크기(Global Batch Size)는 프로세스별 배치 크기(Per-Process Batch Size), 참여하는 데이터 병렬 프로세스(Data-Parallel Process)의 수, 기울기 누적 단계(Gradient Accumulation Step)의 수에 의해 결정된다. 동일한 지역 배치 크기(Local Batch Size)를 유지하면서 GPU 수를 증가시키면 유효 전역 배치 크기(Effective Global Batch Size)가 증가한다. 이러한 변화는 최적화 동역학(Optimization Dynamics), 수렴 동작(Convergence Behavior), 학습률 선택(Learning Rate Selection), 전체 최적화기 갱신 횟수에 영향을 미칠 수 있다.

기울기 누적(Gradient Accumulation)은 개별 GPU의 메모리 용량(Memory Capacity)을 초과하지 않으면서 유효 배치 크기(Effective Batch Size)를 증가시키기 위해 DDP와 통합될 수 있다. no_sync() 컨텍스트 관리자(Context Manager)는 중간 순전파 및 역전파 과정이 기울기 동기화 없이 실행되도록 한다. 통신은 마지막 누적 단계(Accumulation Step)에서 수행되며, 손실이 적절하게 스케일링된 경우 의도한 누적 기울기 갱신(Accumulated Gradient Update)을 유지하면서 동기화 빈도(Synchronization Frequency)를 줄일 수 있다.

자동 혼합 정밀도(Automatic Mixed Precision, AMP)는 DDP 워크플로에서 추가적인 가속 기회(Acceleration Opportunity)를 제공한다. PyTorch는 torch.autocast를 통한 자동 자료형 변환(Automatic Casting)과 필요한 경우 torch.amp.GradScaler를 통한 기울기 스케일링(Gradient Scaling)을 지원한다. 혼합 정밀도(Mixed Precision)와 분산 학습을 결합하면 적절한 정밀도 정책(Precision Policy)과 스케일링 정책(Scaling Policy)을 통해 수치적 안정성(Numerical Stability)을 유지하면서 활성화 메모리 요구사항(Activation Memory Requirement)을 줄이고 연산 처리량(Computational Throughput)을 향상시킬 수 있다.

분산 검증(Distributed Validation)은 참여 프로세스 전체의 평가 결과(Evaluation Result)를 신중하게 집계해야 한다. 지역 손실 값(Local Loss Value), 올바른 예측 횟수(Correct Prediction Count), 샘플 수(Sample Count), 기타 평가 지표 통계(Metric Statistics)를 결합하여 의미 있는 전역 측정값(Global Measurement)을 생성해야 한다. 전체 축소(All-Reduce)와 전체 수집(All-Gather) 같은 집단 통신 연산은 평가 지표 집계(Metric Aggregation)를 지원할 수 있지만, 적절한 방법은 각 평가 지표(Evaluation Metric)의 수학적 특성(Mathematical Characteristic)에 따라 달라진다.

체크포인트 관리(Checkpoint Management)는 여러 분산 프로세스가 동일한 모델 산출물(Model Artifact)을 같은 대상 위치에 동시에 기록하는 것을 방지해야 한다. 일반적인 DDP 워크플로에서는 전역 순위가 0인 프로세스가 모델 매개변수, 최적화기 상태(Optimizer State), 스케줄러 상태(Scheduler State), 학습 진행 상태(Training Progress)를 저장한다. 래핑되기 전의 기반 모델 상태 사전(Underlying Model State Dictionary)을 저장하면 이후 분산 환경과 비분산 환경(Non-Distributed Environment)에서의 복원(Restoration)을 단순화할 수 있다.

분산 재현성(Distributed Reproducibility)을 확보하려면 난수 시드(Random Seed), 데이터셋 샘플링(Dataset Sampling), 소프트웨어 의존성(Software Dependency), 하드웨어 구성(Hardware Configuration), 학습 매개변수(Training Parameter)를 일관되게 제어해야 한다. 난수 생성(Random Number Generation)은 공유 모델 초기화(Shared Model Initialization)와 프로세스별 데이터 변환(Process-Specific Data Transformation)을 모두 고려해야 한다. 설정을 신중하게 제어하더라도 집단 통신 순서(Collective Communication Order)와 부동소수점 산술 연산(Floating-Point Arithmetic)의 차이로 인해 서로 다른 하드웨어 구성 사이에서 완전한 수치적 동일성(Numerical Equivalence)을 확보하지 못할 수 있다.

다중 노드 DDP(Multi-Node DDP)는 네트워크를 통해 연결된 여러 서버에 동일한 데이터 병렬 실행 아키텍처(Data-Parallel Execution Architecture)를 확장한다. 각 노드는 전역 통신 그룹(Global Communication Group)에 참여하는 지역 학습 프로세스(Local Training Process)를 실행한다. 기울기 동기화가 지역 및 원격 가속기(Remote Accelerator) 모두에 걸쳐 수행되어야 하므로 네트워크 대역폭(Network Bandwidth), 통신 지연 시간(Communication Latency), GPU 상호 연결 토폴로지(GPU Interconnect Topology), 워크로드 균형(Workload Balance)이 더욱 중요해진다.

분산 실행(Distributed Execution)은 단일 GPU 학습에서 상대적으로 발생 빈도가 낮은 잠재적 장애 조건(Failure Condition)을 도입한다. 잘못된 순위 할당(Rank Assignment), 호환되지 않는 텐서 형태(Tensor Shape), 불일치한 집단 통신 연산 순서, 불균등한 학습 반복 횟수, 네트워크 장애(Network Failure)는 통신 시간 초과(Communication Timeout) 또는 프로세스 교착 상태(Process Deadlock)를 초래할 수 있다. 효과적인 디버깅(Debugging)을 위해서는 프로세스별 로깅(Process-Specific Logging), 일관된 실행 경로(Execution Path), 적절한 시간 초과 설정(Timeout Setting), 분산 구성에 대한 체계적인 검증(Systematic Validation)이 필요하다.

DDP는 특수한 모델 실행 패턴(Model Execution Pattern)을 처리하기 위한 구성 옵션(Configuration Option)도 제공한다. find_unused_parameters 옵션은 특정 역전파 과정에 참여하지 않는 매개변수를 식별할 수 있으며, static_graph 옵션은 안정적인 실행 동작(Execution Behavior)을 갖는 호환 가능한 학습 그래프(Training Graph)를 최적화할 수 있다. 불필요한 분산 상태 추적(Distributed Bookkeeping)은 추가적인 오버헤드를 유발할 수 있으므로 이러한 옵션은 실제 모델 특성(Model Characteristic)에 따라 선택해야 한다.

기존 DDP의 근본적인 한계는 각 참여 GPU가 일반적으로 매개변수, 기울기, 최적화기 상태를 포함하는 완전한 모델 복제본(Complete Model Replica)을 유지한다는 점이다. 따라서 GPU를 추가하면 전체 연산 용량(Aggregate Computational Capacity)은 증가하지만 개별 복제본에서 사용할 수 있는 메모리 용량이 자동으로 증가하지는 않는다. 완전 샤딩 데이터 병렬화(Fully Sharded Data Parallel, FSDP)와 모델 병렬화(Model Parallelism)는 개별 장치의 메모리 한계(Device Memory Limit)를 초과하는 워크로드를 위한 대안적 접근 방식을 제공한다.

성능 프로파일링(Performance Profiling)은 DDP가 실질적인 가속 효과(Acceleration Effect)를 제공하는지 판단하는 데 필수적이다. 관련 측정 항목에는 학습 처리량(Training Throughput), GPU 활용률(GPU Utilization), 메모리 사용량(Memory Consumption), 통신 오버헤드, 데이터 로딩 지연 시간(Data Loading Latency), 병렬 효율성(Parallel Efficiency)이 포함된다. PyTorch 프로파일러(PyTorch Profiler)와 하드웨어 모니터링 유틸리티(Hardware Monitoring Utility)는 연산 병목 현상(Computational Bottleneck), 비효율적인 집단 통신, 기울기 동기화와 역전파 연산 사이의 불충분한 중첩을 식별하는 데 도움을 준다.

효과적인 PyTorch DDP 워크플로는 검증된 단일 GPU 구현(Single-GPU Implementation)에서 시작하여 여러 GPU와 컴퓨팅 노드로 점진적으로 확장된다. 확장 과정(Scaling Process) 전반에서 분산 구성(Distributed Configuration), 데이터셋 분할(Dataset Partitioning), 기울기 동기화, 체크포인트 관리, 평가 일관성(Evaluation Consistency)을 검증해야 한다. 궁극적인 목적은 단순히 가속기 수를 최대화하는 것이 아니라 신뢰성(Reliability), 재현성(Reproducibility), 연산 효율성(Computational Efficiency)을 갖춘 분산 학습을 구현하는 것이다.

## 09.03 JAX pmap and sharding Workflow [w/Code]

![](images/image4.png){width="7.268055555555556in" height="7.268055555555556in"}

JAX는 조합 가능한 함수 변환(Composable Function Transformation), 자동 미분(Automatic Differentiation), 컴파일러 기반 최적화(Compiler-Based Optimization)를 통해 분산 및 가속 머신러닝(Distributed and Accelerated Machine Learning)을 위한 유연한 연산 프레임워크(Computational Framework)를 제공한다. 주로 특수 학습 래퍼(Training Wrapper)를 통해 모델 복제본을 분산하는 기존 프레임워크와 달리, JAX는 개발자가 CPU, GPU, 텐서 처리 장치(Tensor Processing Unit, TPU)에 걸쳐 함수 변환과 배열 샤딩(Array Sharding)을 통해 병렬 연산(Parallel Computation)을 표현할 수 있도록 한다.

JAX의 분산 실행 아키텍처(Distributed Execution Architecture)는 컴파일 인프라(Compilation Infrastructure)와 긴밀하게 통합되어 있다. JAX는 수치 연산 함수(Numerical Function)를 추적하여 사용 가능한 하드웨어에 맞게 컴파일하고 최적화할 수 있는 중간 표현(Intermediate Representation)으로 변환한다. 이러한 접근 방식은 연산 작업(Computational Operation), 메모리 배치(Memory Placement), 장치 간 통신(Inter-Device Communication)을 통합 실행 모델(Unified Execution Model) 내에서 조정할 수 있도록 하며, 데이터 병렬화(Data Parallelism)와 모델 병렬화(Model Parallelism)를 모두 지원한다.

pmap 변환(pmap Transformation)은 여러 장치에 걸쳐 병렬 연산을 실행하기 위한 기존의 대표적인 메커니즘(Mechanism)이다. 입력 배열(Input Array)의 서로 다른 부분에 함수를 독립적으로 적용하면서 참여 장치 사이의 통신 메커니즘을 제공한다. 일반적인 데이터 병렬 학습(Data-Parallel Training)에서 각 장치는 모델 매개변수(Model Parameter)의 복제본(Replica)을 유지하면서 학습 데이터(Training Data)의 서로 다른 부분집합(Subset)을 처리한다.

jax.pmap의 실행 모델(Execution Model)은 단일 프로그램 다중 데이터(Single Program Multiple Data, SPMD) 병렬화를 기반으로 한다. 각 참여 장치는 할당된 데이터에 대해 동일한 연산 함수(Computational Function)를 실행한다. 개별 장치가 서로 다른 입력 값(Input Value)을 처리하더라도 집단 통신 연산(Collective Communication Operation)을 통해 정보를 교환하고 중간 결과(Intermediate Result)를 집계하며, 분산 학습(Distributed Training) 전반에서 일관된 연산 상태(Computational State)를 유지할 수 있다.

장치 탐색(Device Discovery)은 JAX 분산 워크플로(Distributed Workflow)를 구성하는 중요한 초기 단계이다. jax.devices(), jax.local_devices(), jax.device_count(), jax.local_device_count()와 같은 함수는 사용 가능한 가속기(Accelerator)에 대한 정보를 제공한다. 개발자는 이러한 정보를 활용하여 적절한 병렬화 구성(Parallelization Configuration)을 결정하고 장치 할당(Device Assignment)을 설정하며, 실행 환경(Execution Environment)이 의도한 연산 자원(Computational Resource)을 올바르게 인식하는지 검증할 수 있다.

일반적인 pmap 기반 학습 워크플로(pmap-Based Training Workflow)에서는 모델 매개변수와 최적화기 상태(Optimizer State)가 참여 장치 전체에 복제된다. 각 장치는 학습 배치(Training Batch)의 지역 부분(Local Portion)을 전달받아 독립적으로 순전파(Forward Propagation)와 기울기 계산(Gradient Computation)을 수행한다. 이후 계산된 기울기(Gradient)는 집단 통신 연산을 통해 집계되며, 모든 복제본이 동기식 데이터 병렬 학습(Synchronous Data-Parallel Training)에서 일관된 매개변수 갱신(Parameter Update)을 수행할 수 있도록 한다.

집단 통신(Collective Communication)은 분산 연산(Distributed Computation) 사이의 동기화(Synchronization)를 유지하는 데 필수적이다. JAX는 이름이 지정된 병렬 축(Named Parallel Axis)에 걸쳐 평균(Averaging), 합산(Summation), 수집(Gathering)을 수행하기 위한 jax.lax.pmean(), jax.lax.psum(), jax.lax.all_gather()와 같은 연산을 제공한다. 이러한 연산은 개발자가 학습(Training), 평가(Evaluation), 기타 분산 수치 연산(Distributed Numerical Computation) 과정에서 장치 간 정보 교환 및 집계 방식을 명시적으로 정의할 수 있도록 한다.

jax.pmap의 axis_name 인수(Argument)는 매핑된 병렬 차원(Mapped Parallel Dimension)에 대한 논리적 식별자(Logical Identifier)를 설정한다. 집단 통신 연산은 이러한 식별자를 참조하여 참여 장치 그룹(Device Group)을 결정한다. 예를 들어, jax.lax.pmean()을 사용하면 이름이 지정된 장치 축(Named Device Axis)에 걸쳐 기울기 텐서(Gradient Tensor)의 평균을 계산할 수 있다. 지역 배치(Local Batch)와 손실 정규화(Loss Normalization)가 적절하게 구성된 경우 복제된 모델은 동일한 기울기 갱신(Gradient Update)을 적용받는다.

분산 입력 준비(Distributed Input Preparation)를 위해서는 배열 차원(Array Dimension)과 장치별 배치 크기(Device-Specific Batch Size)를 신중하게 관리해야 한다. 일반적인 pmap 워크플로에서 매핑된 입력 배열(Mapped Input Array)의 첫 번째 차원(Leading Dimension)은 참여하는 지역 장치(Local Device)의 수에 해당한다. 나머지 차원은 장치별 배치(Per-Device Batch)와 특징 구조(Feature Structure)를 나타낸다. 잘못된 입력 차원(Input Dimension)이나 일관되지 않은 배치 크기(Batch Size)는 병렬 실행 실패 또는 의도하지 않은 연산 동작(Computational Behavior)을 초래할 수 있다.

JAX의 난수 생성(Random Number Generation)은 의사 난수 생성기 키(Pseudorandom Number Generator Key)를 기반으로 하는 명시적 함수형 프로그래밍 모델(Explicit Functional Programming Model)을 따른다. 분산 학습에서는 장치와 학습 단계(Training Step)에 걸쳐 독립적인 난수 스트림(Random Stream)을 제공하기 위해 적절한 키 분할(Key Splitting) 또는 키 폴딩(Key Folding)이 필요하다. 이러한 메커니즘은 드롭아웃(Dropout), 무작위 데이터 증강(Random Data Augmentation), 매개변수 초기화(Parameter Initialization), 샘플링 기반 학습 알고리즘(Sampling-Based Learning Algorithm)과 같은 확률적 연산(Stochastic Operation)에서 특히 중요하다.

pmap은 복제 기반 데이터 병렬 실행(Replicated Data-Parallel Execution)을 위한 접근성이 높은 방법을 제공하지만, 복잡한 분산 배열 배치(Distributed Array Layout)를 처리할 때 프로그래밍 모델(Programming Model)에 한계가 있다. 대규모 신경망(Large Neural Network)은 매개변수, 기울기, 최적화기 상태, 중간 활성화 값(Intermediate Activation)을 여러 장치에 걸쳐 분할해야 할 수 있다. JAX 샤딩 메커니즘(Sharding Mechanism)은 분산 배열 배치(Distributed Array Placement)와 연산 분할(Computational Partitioning)에 대한 더욱 표현력 높은 제어 방식을 제공하여 이러한 요구사항을 해결한다.

배열 샤딩(Array Sharding)은 논리적 배열(Logical Array)의 요소가 물리적 연산 장치(Physical Computational Device)에 어떻게 분산되는지를 정의한다. 배열은 완전히 복제(Fully Replicated)되거나 선택된 차원에 따라 분할(Partitioned)될 수 있으며, 복제(Replication)와 분할(Partitioning)을 결합한 방식으로 분산될 수도 있다. 이러한 추상화(Abstraction)는 기반 저장 공간(Underlying Storage)이 여러 가속기에 분산되어 있더라도 개발자가 대규모 텐서(Large Tensor)를 통합된 논리적 객체(Unified Logical Object)로 표현할 수 있도록 한다.

jax.Array 추상화(jax.Array Abstraction)는 단일 장치에 존재하거나 여러 장치에 걸쳐 분산될 수 있는 배열에 대한 통합 표현(Unified Representation)을 제공한다. 각 분산 배열(Distributed Array)은 전역 형태(Global Shape), 데이터 유형(Data Type), 샤딩 구성(Sharding Configuration)을 설명하는 정보를 포함한다. 개발자는 배열 배치(Array Placement)와 지역적으로 접근 가능한 샤드(Locally Addressable Shard)를 검사하여 사용 가능한 하드웨어 인프라(Hardware Infrastructure) 내부에서 연산 데이터(Computational Data)가 물리적으로 어떻게 분산되어 있는지 파악할 수 있다.

장치 메시(Device Mesh)는 연산 장치를 하나 이상의 이름이 지정된 차원(Named Dimension)으로 논리적으로 구성한 구조를 나타낸다. JAX는 샤딩 API(Sharding API)를 통해 메시 추상화(Mesh Abstraction)를 제공하며, 병렬화 요구사항(Parallelization Requirement)에 따라 물리적 가속기를 구성할 수 있도록 한다. 예를 들어, 2차원 메시(Two-Dimensional Mesh)는 데이터 병렬화와 모델 병렬화를 위한 별도의 축을 포함할 수 있으며, 이를 통해 하이브리드 분산 학습 구성(Hybrid Distributed Training Configuration)을 구현할 수 있다.

분할 명세(PartitionSpec)는 논리적 배열 차원(Logical Array Dimension)이 이름이 지정된 장치 메시 축(Device Mesh Axis)에 어떻게 대응하는지를 정의한다. 메시 축과 연결된 텐서 차원(Tensor Dimension)은 해당 축을 따라 여러 장치에 분할되며, 할당되지 않은 메시 축은 복제를 나타낸다. 이러한 선언적 명세(Declarative Specification)는 개발자가 저수준 텐서 슬라이싱(Low-Level Tensor Slicing), 장치 간 전송(Device Transfer), 통신 절차(Communication Procedure)를 수동으로 구현하지 않고도 분산 메모리 배치(Distributed Memory Layout)를 표현할 수 있도록 한다.

이름 기반 샤딩(NamedSharding)은 장치 메시와 분할 명세를 결합하여 구체적인 배열 분산 구성(Array Distribution Configuration)을 설정한다. 개발자는 NamedSharding과 jax.device_put()을 함께 사용하여 지정된 배치 구조(Specified Layout)에 따라 배열을 배치할 수 있다. 이러한 접근 방식은 분산 연산 환경(Distributed Computational Environment)에서 모델 매개변수, 학습 배치, 최적화기 상태, 중간 텐서(Intermediate Tensor)의 배치를 명시적으로 제어할 수 있도록 한다.

현대적인 JAX 워크플로는 분산 수치 연산 함수(Distributed Numerical Function)를 컴파일하기 위해 jax.jit와 샤딩 명세(Sharding Specification)를 함께 사용하는 방향으로 발전하고 있다. 입력 및 출력 샤딩 구성(Input and Output Sharding Configuration)은 예상되는 배열 배치를 정의하며, 컴파일러 기반 분할(Compiler-Based Partitioning)은 함수 실행에 필요한 통신 및 연산 작업을 결정한다. 이러한 접근 방식은 애플리케이션 코드(Application Code)에서 모든 통신 연산을 수동으로 표현하지 않고도 분산 실행을 지원한다.

jax.shard_map 변환(jax.shard_map Transformation)은 개별 배열 샤드(Individual Array Shard) 수준에서 연산을 표현하기 위한 상호 보완적인 접근 방식을 제공한다. 샤딩된 배열(Sharded Array)을 사용하는 전역 관점 프로그래밍(Global-View Programming)과 달리, shard_map은 개발자가 지역 연산(Local Computation)을 정의하고 집단 통신을 명시적으로 관리할 수 있도록 한다. 특수 병렬 알고리즘(Specialized Parallel Algorithm)에서 장치 지역 연산(Device-Local Operation), 통신 패턴(Communication Pattern), 분산 실행 동작(Distributed Execution Behavior)을 정밀하게 제어해야 하는 경우 특히 유용하다.

샤딩 기반 JAX 워크플로(Sharding-Based JAX Workflow)에서 데이터 병렬화는 일반적으로 지정된 메시 축을 따라 학습 배치를 분할하면서 해당 축에 걸쳐 모델 매개변수를 복제한다. 반면 모델 병렬화는 선택된 매개변수 텐서(Parameter Tensor)와 관련 연산을 여러 장치에 분할한다. 이러한 접근 방식을 결합하면 더 큰 모델을 학습하는 동시에 분산 연산 자원 전체에서 데이터 처리량(Data Processing Throughput)을 증가시킬 수 있다.

텐서 병렬화(Tensor Parallelism)는 가중치 행렬(Weight Matrix)과 활성화 텐서(Activation Tensor)를 적절한 차원에 따라 분할함으로써 구현할 수 있다. 행렬 곱셈(Matrix Multiplication)과 관련 연산은 부분 결과(Partial Result)를 결합하거나 중간 텐서를 재분산(Redistribution)하기 위해 집단 통신을 필요로 할 수 있다. 텐서 병렬화의 효율성은 텐서 차원, 연산 집약도(Computational Intensity), 통신 대역폭(Communication Bandwidth), 연속적인 연산 사이의 샤딩 배치 호환성(Sharding Layout Compatibility)에 따라 달라진다.

다중 호스트 JAX 실행(Multi-Host JAX Execution)은 여러 상호 연결된 서버에 걸쳐 분산 연산을 확장한다. jax.distributed.initialize() 함수는 장치가 초기화되거나 연산 워크로드(Computational Workload)가 실행되기 전에 분산 런타임(Distributed Runtime)을 구축한다. 참여 프로세스는 사용 가능한 연산 자원에 대한 공유 관점(Shared View)을 구성하기 위해 일관된 조정자 설정(Coordinator Setting), 프로세스 식별자(Process Identifier), 클러스터 구성(Cluster Configuration)을 사용해야 한다.

다중 호스트 워크플로(Multi-Host Workflow)는 전역적으로 분산된 배열(Globally Distributed Array)과 지역적으로 접근 가능한 배열 샤드(Locally Addressable Array Shard)를 구분해야 한다. 논리적 배열이 전체 클러스터(Cluster)에 걸쳐 분산되어 있더라도 개별 프로세스는 자신의 호스트(Host)에 연결된 장치에만 직접 접근할 수 있다. 따라서 분산 입력 파이프라인(Distributed Input Pipeline)은 불필요한 데이터 중복(Data Duplication)과 통신 오버헤드(Communication Overhead)를 방지하기 위해 프로세스별 데이터 로딩(Process-Specific Data Loading)과 전역 배열 구성(Global Array Construction)을 조정해야 한다.

통신 효율성(Communication Efficiency)은 분산 JAX 성능(Distributed JAX Performance)을 결정하는 주요 요소이다. 부적절한 샤딩 구성은 빈번한 텐서 재분산(Tensor Redistribution), 집단 통신, 동기화 지연(Synchronization Delay)을 초래할 수 있다. 고대역폭 상호 연결(High-Bandwidth Interconnect)은 이러한 비용을 완화할 수 있지만, 효과적인 병렬화를 위해서는 배열 배치, 모델 아키텍처(Model Architecture), 연산 의존성(Computational Dependency), 사용 가능한 가속기의 물리적 토폴로지(Physical Topology) 사이의 신중한 정합(Alignment)이 필요하다.

분산 JAX 학습 워크플로를 개발할 때는 컴파일 동작(Compilation Behavior)도 고려해야 한다. 입력 형태(Input Shape), 데이터 유형, 정적 인수(Static Argument), 관련 샤딩 구성의 변경은 추가적인 컴파일(Additional Compilation)을 유발할 수 있다. 안정적인 텐서 형태(Tensor Shape)와 일관된 실행 구성(Execution Configuration)을 유지하면 컴파일 오버헤드(Compilation Overhead)를 줄이고 서로 다른 하드웨어 구성(Hardware Configuration)에서 정상 상태 학습 처리량(Steady-State Training Throughput)을 더욱 의미 있게 비교할 수 있다.

분산 JAX 모델의 체크포인팅(Checkpointing)은 모델 매개변수, 최적화기 상태, 학습 진행 상태(Training Progress), 관련 배열 메타데이터(Array Metadata)를 보존해야 한다. Orbax와 같은 라이브러리(Library)는 샤딩된 배열과 분산 실행에 적합한 체크포인팅 메커니즘(Checkpointing Mechanism)을 제공한다. 복원 절차(Restoration Procedure)는 기존 장치 구성(Original Device Configuration)과 대상 장치 구성(Target Device Configuration) 사이의 잠재적 차이를 고려해야 하며, 특히 서로 다른 수의 가속기를 사용하여 학습을 재개하는 경우 중요하다.

성능 평가(Performance Evaluation)는 컴파일 시간(Compilation Time)과 실제 연산 실행 시간(Computational Execution Time)을 구분해야 한다. JAX는 비동기 디스패치(Asynchronous Dispatch)를 지원하므로 벤치마킹(Benchmarking)에서는 경과 시간(Elapsed Time)을 측정하기 전에 장치 연산이 완료되었는지 확인해야 한다. block_until_ready()와 같은 함수는 JAX 프로파일링 유틸리티(Profiling Utility)와 함께 학습 처리량(Training Throughput), 메모리 활용률(Memory Utilization), 통신 오버헤드, 분산 확장 효율성(Distributed Scaling Efficiency)을 더욱 정확하게 평가할 수 있도록 한다.

효과적인 JAX 분산 워크플로는 검증된 단일 장치 구현(Single-Device Implementation)에서 시작하여 복제 기반 병렬 실행(Replicated Parallel Execution)과 더욱 발전된 배열 샤딩을 점진적으로 도입한다. 기존 pmap 기반 워크플로는 일반적인 데이터 병렬화에서 여전히 유용하며, 샤딩 기반 접근 방식은 복잡한 분산 아키텍처(Distributed Architecture)에 대해 더욱 높은 유연성(Flexibility)을 제공한다. 전략 선택(Strategy Selection)은 연산 효율성(Computational Efficiency), 수치적 일관성(Numerical Consistency), 메모리 확장성(Memory Scalability), 운영 신뢰성(Operational Reliability)을 우선적으로 고려해야 한다.

## 09.04 Mixed Precision and AMP [w/Code]

![](images/image5.png){width="7.268055555555556in" height="7.268055555555556in"}

혼합 정밀도 학습(Mixed Precision Training)은 머신러닝 워크플로(Machine Learning Workflow) 내부에서 서로 다른 정밀도 수준(Precision Level)의 수치 표현(Numerical Representation)을 결합하는 연산 최적화 기법(Computational Optimization Technique)이다. 모든 연산을 32비트 부동소수점 산술 연산(32-bit Floating-Point Arithmetic)으로 수행하는 대신, 혼합 정밀도는 적합한 연산을 선택적으로 낮은 정밀도에서 실행하면서 수치적 안정성(Numerical Stability)이 필수적인 부분에서는 높은 정밀도를 유지한다. 이러한 접근 방식은 연산 처리량(Computational Throughput)과 메모리 효율성(Memory Efficiency)을 향상시킨다.

자동 혼합 정밀도(Automatic Mixed Precision, AMP)는 지원되는 연산 작업(Computational Operation)에 적합한 수치 형식(Numerical Format)을 자동으로 결정함으로써 혼합 정밀도 학습을 확장한다. 현대 딥러닝 프레임워크(Deep Learning Framework)는 AMP를 학습 워크플로(Training Workflow)에 통합하여 개발자가 개별 텐서(Tensor)를 수동으로 변환하거나 모델 아키텍처(Model Architecture)를 재설계해야 하는 필요성을 줄인다. 자동 정밀도 관리(Automatic Precision Management)는 신뢰할 수 있는 최적화 동작(Optimization Behavior)을 유지하면서 가속 실행(Accelerated Execution)을 가능하게 한다.

딥러닝에서 일반적으로 사용되는 수치 형식은 32비트 부동소수점(Floating Point 32-bit, FP32)으로, 수치 범위(Numerical Range), 정밀도(Precision), 연산 효율성(Computational Efficiency) 사이의 균형을 제공한다. FP32는 1비트의 부호 비트(Sign Bit), 8비트의 지수 비트(Exponent Bit), 23비트의 소수부 비트(Fraction Bit)로 구성된다. FP32는 다양한 워크로드(Workload)에서 안정적인 수치 연산(Numerical Computation)을 지원하지만, 메모리 요구사항(Memory Requirement)과 산술 연산 비용(Arithmetic Cost)은 대규모 신경망(Large Neural Network)의 학습 성능(Training Performance)을 제한할 수 있다.

16비트 부동소수점 형식(Floating Point 16-bit, FP16)은 1비트의 부호 비트, 5비트의 지수 비트, 10비트의 소수부 비트를 사용하여 수치 저장 요구사항(Numerical Storage Requirement)을 줄인다. FP32와 비교할 때 FP16은 개별 텐서에 대해 약 절반의 메모리만 필요하며, 호환 가능한 가속기(Compatible Accelerator)에서 더욱 빠른 산술 연산을 가능하게 한다. 그러나 상대적으로 좁은 수치 범위로 인해 학습 과정에서 수치적 오버플로(Numerical Overflow)와 언더플로(Numerical Underflow)가 발생할 가능성이 증가한다.

브레인 부동소수점 16비트(Brain Floating Point 16, BF16)는 FP32의 8비트 지수부(Exponent Field)를 유지하면서 소수부(Fraction Field)를 7비트로 줄인 대안적인 저정밀도 표현(Lower-Precision Representation)을 제공한다. 이러한 형식은 FP32와 거의 동일한 수치 범위를 유지하지만 상대적으로 낮은 수치 정밀도(Numerical Precision)를 제공한다. 넓은 동적 범위(Dynamic Range)로 인해 BF16은 FP16에서 일반적으로 요구되는 손실 스케일링(Loss Scaling) 없이 대규모 신경망을 학습하는 데 특히 유용하다.

현대 GPU와 특수 인공지능 가속기(Specialized AI Accelerator)는 저정밀도 산술 연산(Lower-Precision Arithmetic)에 대한 하드웨어 수준 지원(Hardware-Level Support)을 제공한다. NVIDIA 텐서 코어(NVIDIA Tensor Core)와 전용 행렬 곱셈 장치(Dedicated Matrix Multiplication Unit) 같은 기술은 FP16, BF16 및 기타 지원되는 수치 형식을 사용하는 연산을 가속한다. 따라서 행렬 곱셈(Matrix Multiplication)과 합성곱(Convolution)을 포함한 연산 집약적 작업(Computationally Intensive Operation)은 기존 FP32 실행보다 상당히 높은 처리량을 달성할 수 있다.

혼합 정밀도 학습은 모든 연산 작업에서 동일한 수치 표현을 사용할 필요가 없다. 행렬 곱셈, 합성곱 및 기타 적합한 텐서 연산(Tensor Operation)은 낮은 정밀도에서 실행될 수 있으며, 수치적으로 민감한 연산(Numerically Sensitive Operation)은 FP32를 유지할 수 있다. 이러한 연산에는 프레임워크 정책(Framework Policy)과 모델 요구사항(Model Requirement)에 따라 일부 축소 연산(Reduction Operation), 정규화 계산(Normalization Computation), 손실 계산(Loss Computation), 매개변수 갱신(Parameter Update) 등이 포함된다.

자동 자료형 변환(Automatic Casting)은 AMP 기반 워크플로(AMP-Based Workflow)의 핵심 구성 요소이다. 순전파(Forward Propagation) 과정에서 프레임워크는 지원되는 연산을 평가하고 실행 데이터 유형(Execution Data Type)을 결정하는 정밀도 정책(Precision Policy)을 적용한다. 전체 모델을 FP16 또는 BF16으로 영구적으로 변환하는 대신, 자동 자료형 변환은 연산 특성(Operation Characteristic)과 하드웨어 기능(Hardware Capability)에 따라 적합한 수치 표현을 동적으로 선택한다.

고정밀도 매개변수 저장(Higher-Precision Parameter Storage)은 안정적인 최적화(Stable Optimization)를 유지하는 데 중요한 역할을 수행한다. 많은 혼합 정밀도 구현(Mixed Precision Implementation)은 적합한 연산 작업에서 저정밀도 표현을 사용하면서 모델 매개변수(Model Parameter)를 FP32로 유지한다. 이러한 구성은 반올림(Rounding)으로 인해 손실될 수 있는 작은 매개변수 갱신 값(Small Parameter Update)을 보존하는 데 도움을 주며, 특히 작은 학습률(Learning Rate)이나 기울기(Gradient)를 사용하는 장시간 학습(Extended Training)에서 중요하다.

기울기 계산(Gradient Computation)은 기울기 값(Gradient Value)이 모델 매개변수나 중간 활성화 값(Intermediate Activation)보다 상당히 작을 수 있기 때문에 추가적인 수치적 문제(Numerical Challenge)를 발생시킨다. FP16을 사용할 때 충분히 작은 기울기는 언더플로가 발생하여 0이 될 수 있다. 반복적인 기울기 언더플로(Gradient Underflow)는 의미 있는 매개변수 갱신을 방해하고 학습 효과(Learning Effectiveness)를 감소시키며 심층 신경망(Deep Neural Network)의 수렴 동작(Convergence Behavior)에 부정적인 영향을 미칠 수 있다.

손실 스케일링(Loss Scaling)은 역전파(Backward Propagation) 이전에 학습 손실(Training Loss)에 스케일링 계수(Scaling Factor)를 곱함으로써 기울기 언더플로 문제를 해결한다. 이러한 연산은 기울기 크기(Gradient Magnitude)를 증가시켜 작은 값도 저정밀도 산술 연산에서 표현할 수 있도록 한다. 최적화기(Optimizer)가 모델 매개변수를 갱신하기 전에 기울기를 동일한 스케일링 계수로 나누어 원래 의도한 수치적 크기(Numerical Magnitude)를 복원하고 최적화 절차(Optimization Procedure)를 유지한다.

정적 손실 스케일링(Static Loss Scaling)은 학습 과정 전체에서 사전에 결정된 스케일링 계수를 사용한다. 이러한 접근 방식은 비교적 단순하지만 학습 중에 기울기 분포(Gradient Distribution)가 변화할 수 있으므로 적절한 계수를 선택하기 어려울 수 있다. 지나치게 작은 계수는 언더플로를 방지하지 못할 수 있으며, 지나치게 큰 계수는 오버플로를 발생시켜 무한대 값(Infinite Value)이나 정의되지 않은 수치 값(Undefined Numerical Value)을 생성할 수 있다.

동적 손실 스케일링(Dynamic Loss Scaling)은 관찰된 기울기 동작(Gradient Behavior)에 따라 스케일링 계수를 자동으로 조정한다. 비유한 기울기(Non-Finite Gradient)가 감지되면 일반적으로 최적화기 갱신(Optimizer Update)을 건너뛰고 스케일링 계수를 감소시킨다. 충분한 횟수의 학습 단계(Training Step)가 성공적으로 수행된 이후에는 해당 계수를 증가시킬 수 있다. 이러한 적응형 메커니즘(Adaptive Mechanism)은 스케일링 매개변수(Scaling Parameter)에 대한 광범위한 수동 조정(Manual Tuning) 없이 수치적 강건성(Numerical Robustness)을 향상시킨다.

PyTorch는 torch.autocast와 torch.amp.GradScaler를 통해 자동 혼합 정밀도를 통합한다. autocast 컨텍스트 관리자(Context Manager)는 순전파 및 손실 계산 과정에서 연산별 정밀도 정책(Operation-Specific Precision Policy)을 적용한다. GradScaler는 손실 스케일링, 기울기 역스케일링(Gradient Unscaling), 비유한 기울기 감지(Non-Finite Gradient Detection), 최적화기 갱신 조정(Optimizer Update Coordination)을 관리하여 호환 가능한 하드웨어에서 효율적인 FP16 학습을 위한 구조화된 워크플로(Structured Workflow)를 제공한다.

일반적인 PyTorch AMP 학습 반복(Training Iteration)은 기존 기울기를 초기화하고 autocast 컨텍스트 내부에서 순전파를 실행하는 것으로 시작한다. 계산된 손실은 역전파 이전에 스케일링되며, 이후 필요한 경우 기울기에 대한 역스케일링이 수행된다. 스케일러(Scaler)는 최적화기 갱신을 조정하고 이후 스케일링 상태(Scaling State)를 변경한다. 이러한 워크플로는 기존 PyTorch 학습 루프(Training Loop)와 자연스럽게 통합된다.

TensorFlow와 Keras는 구성 가능한 데이터 유형 정책(Configurable Data Type Policy)을 통해 혼합 정밀도 기능(Mixed Precision Capability)을 제공한다. mixed_float16 및 mixed_bfloat16과 같은 정책은 일반적으로 변수를 FP32로 유지하면서 호환 가능한 계층(Compatible Layer)이 저정밀도 연산을 수행할 수 있도록 한다. Keras는 지원되는 학습 워크플로에 손실 스케일링을 통합할 수 있으며, 사용자 정의 학습 루프(Custom Training Loop)에서는 손실 스케일링 최적화기(Loss Scaling Optimizer)를 통한 명시적인 관리(Explicit Management)가 필요할 수 있다.

JAX는 명시적 데이터 유형 선택(Explicit Data Type Selection), 수치 자료형 변환(Numerical Casting), 구성 가능한 연산 정밀도(Configurable Computational Precision)를 통해 혼합 정밀도를 지원한다. Flax와 같은 라이브러리(Library)는 개발자가 매개변수 저장 유형(Parameter Storage Type)과 연산 데이터 유형(Computational Data Type)을 구분할 수 있도록 한다. 혼합 정밀도 정책(Mixed Precision Policy)은 컴파일된 함수(Compiled Function), 자동 미분(Automatic Differentiation), 분산 배열 샤딩(Distributed Array Sharding)과 통합될 수 있지만, 학습 프레임워크(Training Framework)에 따라 손실 스케일링을 위한 추가 구현(Additional Implementation)이 필요할 수 있다.

혼합 정밀도는 여러 GPU와 컴퓨팅 노드(Computing Node)에 걸쳐 연산을 가속하기 위해 분산 데이터 병렬 학습(Distributed Data-Parallel Training)과 결합될 수 있다. 각 모델 복제본(Model Replica)은 동기화된 기울기 집계(Synchronized Gradient Aggregation)에 참여하면서 적합한 연산을 저정밀도로 수행한다. 그러나 통신 데이터 유형(Communication Data Type)의 정밀도가 반드시 자동으로 감소하는 것은 아니며, 전체 성능 향상(Performance Improvement)은 연산 가속(Computational Acceleration)과 통신 효율성(Communication Efficiency)에 의해 결정된다.

메모리 효율성(Memory Efficiency)은 혼합 정밀도 학습의 주요 장점 중 하나이다. 저정밀도 활성화 값(Lower-Precision Activation)과 임시 텐서(Temporary Tensor)는 가속기 메모리 사용량(Accelerator Memory Consumption)을 상당히 감소시켜 더 큰 학습 배치(Training Batch), 더 높은 입력 해상도(Input Resolution), 더욱 복잡한 신경망 아키텍처(Neural Network Architecture)를 사용할 수 있도록 한다. 실제 메모리 절감(Memory Saving) 효과는 저정밀도로 저장되는 텐서의 비율과 최적화기 상태(Optimizer State) 및 모델 매개변수의 메모리 요구사항에 따라 달라진다.

혼합 정밀도 학습은 가속기 메모리 한계(Accelerator Memory Limit)를 초과하지 않으면서 유효 배치 크기(Effective Batch Size)를 증가시키기 위해 기울기 누적(Gradient Accumulation)과 통합될 수 있다. 손실 스케일링을 사용하는 경우 스케일링 계수는 하나의 누적 주기(Accumulation Cycle) 전체에서 일관되게 유지되어야 한다. 의도한 누적 기울기 계산(Accumulated Gradient Computation)을 보존하기 위해 기울기 역스케일링, 비유한 값 감지(Non-Finite Value Detection), 최적화기 갱신은 적절한 처리 경계(Processing Boundary)에서 수행되어야 한다.

기울기 클리핑(Gradient Clipping)은 FP16 손실 스케일링과 결합할 때 특별한 주의가 필요하다. 클리핑 연산(Clipping Operation)은 일반적으로 기울기에 대한 역스케일링이 수행된 이후에 적용되어야 하며, 이를 통해 클리핑 임계값(Clipping Threshold)이 실제 수치적 크기에 대응하도록 해야 한다. 스케일링된 기울기(Scaled Gradient)에 클리핑을 직접 적용하면 최적화 과정(Optimization Process)이 의도하지 않게 변경되어 매개변수 갱신이 과도하게 제한되고 모델 수렴(Model Convergence)이 저하될 수 있다.

수치적 안정성(Numerical Stability)은 혼합 정밀도 학습 전반에서 평가되어야 한다. 엔지니어는 학습 손실, 기울기 노름(Gradient Norm), 비유한 값(Non-Finite Value), 건너뛴 최적화기 갱신(Skipped Optimizer Update), 검증 성능(Validation Performance)을 모니터링(Monitoring)해야 한다. 지수 함수(Exponential Function), 로그 함수(Logarithmic Function), 작은 분모(Small Denominator), 대규모 축소 연산(Large Reduction Operation)을 포함하는 연산은 자동 정책(Automatic Policy)이 수치적 불안정성(Numerical Instability)을 충분히 방지하지 못하는 경우 더 높은 정밀도를 요구할 수 있다.

성능 벤치마킹(Performance Benchmarking)은 동등한 실험 조건(Experimental Condition)에서 혼합 정밀도 실행을 검증된 FP32 기준선(FP32 Baseline)과 비교해야 한다. 관련 측정 항목에는 학습 처리량(Training Throughput), 가속기 활용률(Accelerator Utilization), 최대 메모리 사용량(Peak Memory Consumption), 실행 시간(Execution Time), 최종 모델 품질(Final Model Quality)이 포함된다. 실제 가속 효과(Acceleration Effect)를 평가할 때는 컴파일 오버헤드(Compilation Overhead), 초기화 시간(Initialization Time), 웜업 반복(Warmup Iteration)을 정상 상태 실행(Steady-State Execution)과 구분해야 한다.

혼합 정밀도의 효과는 하드웨어 아키텍처(Hardware Architecture), 모델 구조(Model Structure), 텐서 차원(Tensor Dimension), 워크로드 특성(Workload Characteristic)에 따라 달라진다. 행렬 곱셈과 합성곱이 지배적인 모델은 일반적으로 데이터 로딩(Data Loading), 통신(Communication), 순차 처리(Sequential Processing)에 의해 제한되는 워크로드보다 더 큰 이점을 얻는다. 연산 커널(Computational Kernel)이 저정밀도 실행 장치(Lower-Precision Execution Unit)를 효율적으로 활용하지 못하는 경우 하드웨어 지원만으로는 상당한 가속 효과를 보장할 수 없다.

혼합 정밀도를 운영 환경의 학습 파이프라인(Production Training Pipeline)에 도입할 때 재현성(Reproducibility)과 체크포인트 관리(Checkpoint Management)는 여전히 중요하다. 체크포인트(Checkpoint)는 모델 매개변수, 최적화기 상태, 학습 진행 상태(Training Progress), 해당하는 경우 동적 손실 스케일링 상태(Dynamic Loss Scaling State)를 보존해야 한다. 실험 구성(Experiment Configuration)에는 수치 정밀도 정책(Numerical Precision Policy), 가속기 유형(Accelerator Type), 프레임워크 버전(Framework Version), 관련 분산 학습 설정(Distributed Training Setting)도 기록해야 한다.

효과적인 혼합 정밀도 워크플로(Mixed Precision Workflow)는 수치적으로 안정적인 FP32 구현(FP32 Implementation)에서 시작하여 하드웨어 기능과 모델 요구사항에 따라 FP16 또는 BF16을 도입한다. 자동 자료형 변환, 손실 스케일링, 분산 동기화(Distributed Synchronization), 수치적 검증(Numerical Validation)은 체계적으로 통합되어야 한다. 궁극적인 목적은 허용 가능한 수렴 성능(Convergence Performance), 예측 정확도(Predictive Accuracy), 운영 신뢰성(Operational Reliability)을 유지하면서 연산 효율성과 메모리 활용률(Memory Utilization)을 향상시키는 것이다.

## 09.05 Gradient Accumulation [w/Code]

![](images/image6.png){width="7.268055555555556in" height="7.268055555555556in"}

기울기 누적(Gradient Accumulation)은 가속기 메모리 사용량(Accelerator Memory Consumption)을 비례적으로 증가시키지 않으면서 신경망(Neural Network)이 실질적으로 더 큰 학습 샘플 배치(Training Sample Batch)를 처리할 수 있도록 하는 학습 최적화 기법(Training Optimization Technique)이다. 개별 배치마다 모델 매개변수(Model Parameter)를 갱신하는 대신, 여러 개의 작은 배치에서 계산된 기울기(Gradient)를 누적한 후 한 번의 최적화기 갱신(Optimizer Update)을 수행한다. 이러한 접근 방식은 메모리 제약 학습 환경(Memory-Constrained Training Environment)에서 특히 유용하다.

기존 딥러닝 학습 과정(Deep Learning Training Process)은 순전파(Forward Propagation), 손실 계산(Loss Computation), 역전파(Backward Propagation), 매개변수 갱신(Parameter Update)으로 구성된다. 표준 미니 배치 학습(Mini-Batch Training)에서는 각 배치에 대한 기울기가 계산된 후 최적화기(Optimizer)가 모델 매개변수를 갱신한다. 기울기 누적은 기본 학습 목적(Learning Objective)을 유지하면서 기울기 계산 빈도(Gradient Computation Frequency)와 최적화기 갱신 빈도(Optimizer Update Frequency)를 분리함으로써 이러한 워크플로(Workflow)를 변경한다.

마이크로 배치(Micro-Batch)는 개별 순전파 및 역전파 과정에서 처리되는 학습 샘플(Training Sample)의 작은 부분집합(Subset)을 의미한다. 누적 단계(Accumulation Step)는 하나의 최적화기 갱신에 기여하는 마이크로 배치의 수를 정의한다. 예를 들어, 8개의 샘플로 구성된 마이크로 배치를 4회의 누적 단계에 걸쳐 처리하면 모든 샘플을 가속기 메모리에 동시에 저장하지 않고도 32개의 샘플에 해당하는 유효 배치 크기(Effective Batch Size)를 확보할 수 있다.

기울기 누적의 수학적 기반(Mathematical Foundation)은 미분(Differentiation)의 가법적 특성(Additive Property)에 기초한다. 누적 주기(Accumulation Cycle) 전체에서 모델 매개변수가 변경되지 않는 경우 개별 마이크로 배치에서 계산된 기울기를 결합하여 더 큰 배치의 기울기를 근사할 수 있다. 적절한 손실 정규화(Loss Normalization)와 동등한 연산 조건(Computational Condition)이 충족되면 누적 기울기(Accumulated Gradient)는 대규모 배치 기울기(Large-Batch Gradient)와 수학적으로 동등하다.

손실 정규화(Loss Normalization)는 의도한 기울기 크기(Gradient Magnitude)를 유지하는 데 필수적이다. 동일한 크기의 마이크로 배치에서 평균 축소 손실(Mean-Reduced Loss)을 사용하는 경우 일반적으로 역전파 이전에 각 손실을 누적 단계의 수로 나누어야 한다. 적절한 정규화가 수행되지 않으면 누적 기울기가 지나치게 커질 수 있으며, 결과적으로 최적화 동작(Optimization Behavior)이 변경되고 학습 과정에서 불안정성(Instability)이 발생할 수 있다.

기울기 누적은 주로 중간 활성화 값(Intermediate Activation)과 임시 연산 텐서(Temporary Computational Tensor)에 관련된 메모리 요구사항(Memory Requirement)을 감소시킨다. 각 마이크로 배치는 독립적으로 처리되므로 일반적으로 역전파 이후 해당 연산 그래프(Computational Graph)를 해제할 수 있다. 모델 매개변수, 최적화기 상태(Optimizer State), 누적 기울기는 메모리에 유지되므로 기울기 누적이 가속기 메모리 사용의 모든 원인을 제거하는 것은 아니다.

학습 구성(Training Configuration)을 설계할 때 물리적 배치 크기(Physical Batch Size)와 유효 배치 크기(Effective Batch Size)를 구분하는 것이 중요하다. 물리적 배치 크기는 가속기에서 동시에 처리되는 샘플 수를 결정하며, 유효 배치 크기는 하나의 최적화기 갱신에 기여하는 샘플 수를 결정한다. 기울기 누적은 실제 연산 제약(Computational Constraint)과 메모리 제약(Memory Constraint) 내에서 이러한 두 가지 수량을 독립적으로 구성할 수 있도록 한다.

PyTorch에서는 표준 자동 미분 메커니즘(Automatic Differentiation Mechanism)을 사용하여 기울기 누적을 구현할 수 있다. backward()가 호출될 때마다 기울기는 모델 매개변수의 기울기 속성(Gradient Attribute)에 누적된다. 개발자는 누적 주기가 시작되기 전에 기존 기울기를 초기화하고, 연속적인 마이크로 배치에 대해 순전파 및 역전파를 수행하며, 필요한 누적 단계가 완료된 이후에만 optimizer.step()을 호출한다.

PyTorch 기울기 누적 워크플로(Gradient Accumulation Workflow)에서는 optimizer.zero_grad()의 올바른 배치가 필수적이다. 모든 마이크로 배치 이후에 기울기를 초기화하면 이전에 누적된 기울기 정보(Gradient Information)가 제거되어 의도한 대규모 배치 동작(Large-Batch Behavior)을 구현할 수 없다. 반대로 최적화기 갱신이 완료된 이후 기울기를 초기화하지 않으면 기울기 정보가 의도하지 않게 다음 누적 주기로 전달되어 최적화 과정(Optimization Process)을 왜곡할 수 있다.

TensorFlow는 사용자 정의 학습 루프(Custom Training Loop)와 호환 가능한 Keras 최적화기 구성(Optimizer Configuration)을 통해 기울기 누적을 지원한다. 개발자는 tf.GradientTape를 사용하여 개별 마이크로 배치의 기울기를 계산하고 이를 전용 텐서(Dedicated Tensor) 또는 변수(Variable)에 누적할 수 있다. 누적 경계(Accumulation Boundary)에 도달하면 정규화된 기울기(Normalized Gradient)가 최적화기에 전달되며, 다음 학습 주기(Training Cycle)를 위해 누적 버퍼(Accumulation Buffer)가 초기화된다.

JAX는 함수형 프로그래밍 모델(Functional Programming Model)과 학습 상태(Training State)의 명시적 관리를 통해 기울기 누적을 지원한다. 기울기는 jax.grad() 또는 jax.value_and_grad()를 사용하여 계산할 수 있으며, 연속적인 마이크로 배치에 걸쳐 결합될 수 있다. jax.lax.scan()과 같은 컴파일된 제어 흐름 메커니즘(Compiled Control-Flow Mechanism)은 누적 과정을 효율적으로 구성할 수 있으며, Optax와 같은 라이브러리(Library)는 여러 기울기 계산과 최적화기 갱신을 조정하기 위한 메커니즘을 제공한다.

기울기 누적은 분산 데이터 병렬 학습(Distributed Data-Parallel Training)과 결합할 때 특히 높은 가치를 제공한다. 유효 전역 배치 크기(Effective Global Batch Size)는 복제본별 마이크로 배치 크기(Per-Replica Micro-Batch Size), 데이터 병렬 복제본(Data-Parallel Replica)의 수, 누적 단계의 수에 의해 결정된다. 예를 들어, 4개의 GPU가 마이크로 배치마다 각각 8개의 샘플을 처리하고 4회의 누적 단계를 수행하면 유효 전역 배치 크기는 128개의 샘플이 된다.

분산 기울기 동기화(Distributed Gradient Synchronization)는 누적 경계와 신중하게 조정되어야 한다. 최종 누적 기울기만 필요한 상황에서 모든 마이크로 배치 이후에 기울기를 동기화하면 불필요한 통신 오버헤드(Communication Overhead)가 발생할 수 있다. 누적 주기가 완료될 때까지 동기화를 지연시키면 집단 통신 빈도(Collective Communication Frequency)를 줄이고 학습 효율성(Training Efficiency)을 향상시킬 수 있으며, 특히 통신 제약 다중 노드 환경(Communication-Constrained Multi-Node Environment)에서 효과적이다.

PyTorch 분산 데이터 병렬화(DistributedDataParallel, DDP)는 기울기 동기화를 일시적으로 비활성화하기 위한 no_sync() 컨텍스트 관리자(Context Manager)를 제공한다. 중간 순전파 및 역전파 과정은 해당 컨텍스트(Context) 내부에서 실행될 수 있으며, 마지막 누적 단계에서는 정상적인 분산 동기화(Distributed Synchronization)가 수행된다. 이러한 접근 방식은 누적과 손실 정규화가 올바르게 구성된 경우 의도한 동기화된 기울기 갱신(Synchronized Gradient Update)을 유지하면서 통신 오버헤드를 감소시킨다.

TensorFlow 분산 전략(TensorFlow Distributed Strategy)과 샤딩 기반 JAX 워크플로(Sharding-Based JAX Workflow)에서도 기울기 누적은 복제본 수준 연산(Replica-Level Computation)과 집단 통신(Collective Communication)을 고려해야 한다. 개발자는 각 마이크로 배치 이후에 기울기를 집계할 것인지, 지역 누적(Local Accumulation)이 완료된 이후에만 집계할 것인지를 결정해야 한다. 선택된 구현 방식은 참여 연산 장치(Computational Device) 전체에서 일관된 기울기 스케일링(Gradient Scaling), 복제본 동기화(Replica Synchronization), 최적화기 상태 전이(Optimizer State Transition)를 유지해야 한다.

기울기 누적은 가속기 메모리 사용량을 더욱 감소시키기 위해 자동 혼합 정밀도(Automatic Mixed Precision, AMP)와 결합될 수 있다. FP16 손실 스케일링(Loss Scaling)이 활성화된 경우 연속적인 마이크로 배치의 기울기는 일관된 스케일링 계수(Scaling Factor)를 사용하여 누적되어야 한다. 기울기 역스케일링(Gradient Unscaling), 비유한 값 감지(Non-Finite Value Detection), 최적화기 갱신, 스케일링 계수 조정은 일반적으로 유효 배치 경계(Effective Batch Boundary)에서 수행되어야 한다.

기울기 클리핑(Gradient Clipping) 역시 누적 과정(Accumulation Process)과 조정되어야 한다. 개별 마이크로 배치의 기울기에 독립적으로 클리핑을 적용하면 유효 배치의 결합된 기울기(Combined Gradient)에 클리핑을 적용하는 것과 다른 결과가 발생할 수 있다. 기존 대규모 배치 최적화(Large-Batch Optimization)를 재현하는 것이 목적이라면 기울기 클리핑은 일반적으로 누적과 필요한 기울기 역스케일링이 완료된 이후, 최적화기 갱신 직전에 수행되어야 한다.

기울기 누적을 도입할 때 학습률 스케줄링(Learning Rate Scheduling)은 신중하게 해석되어야 한다. 많은 학습률 스케줄러(Learning Rate Scheduler)는 개별 순전파 및 역전파 횟수가 아닌 최적화기 갱신 횟수에 따라 진행된다. 누적 단계의 수를 증가시키면 하나의 에포크(Epoch) 동안 수행되는 최적화기 갱신 횟수가 감소하므로 웜업 기간(Warmup Duration), 감쇠 스케줄(Decay Schedule), 전체 예정 학습 단계 수(Total Scheduled Training Steps)를 조정해야 할 수 있다.

최적화기 상태(Optimizer State)는 일반적으로 누적 기울기가 적용될 때만 갱신되어야 한다. Adam 및 AdamW와 같은 적응형 최적화 알고리즘(Adaptive Optimization Algorithm)은 각 최적화기 갱신에 따라 변화하는 기울기 통계(Gradient Statistics)의 내부 추정값(Internal Estimate)을 유지한다. 모든 마이크로 배치 이후에 이러한 상태를 갱신하면 최적화 동역학(Optimization Dynamics)이 변경되며, 의도한 유효 배치 크기를 사용하는 기존 학습 구성과의 동등성(Equivalence)을 확보할 수 없게 된다.

기울기 누적은 물리적으로 더 큰 배치와의 완전한 수치적 동등성(Numerical Equivalence)을 보장하지 않는다. 배치 정규화(Batch Normalization)는 순전파 과정에서 함께 처리되는 샘플을 기반으로 통계값(Statistics)을 계산하므로 더 작은 마이크로 배치는 서로 다른 정규화 동작(Normalization Behavior)을 발생시킬 수 있다. 배치 의존적 손실 함수(Batch-Dependent Loss Function), 확률적 연산(Stochastic Operation), 부동소수점 누적 순서(Floating-Point Accumulation Order) 역시 누적 학습과 기존 대규모 배치 학습 사이에 차이를 발생시킬 수 있다.

가변 크기 마이크로 배치(Variable-Sized Micro-Batch)는 기울기 정규화(Gradient Normalization)에 대한 추가적인 주의를 요구한다. 마이크로 배치에 포함된 샘플 수가 서로 다른 경우 개별 평균 기울기(Mean Gradient)를 동일한 비중으로 평균하면 학습 샘플에 잘못된 가중치(Weight)가 할당될 수 있다. 따라서 누적 손실(Accumulated Loss) 또는 누적 기울기는 기여하는 전체 샘플 수나 언어 모델 학습(Language Model Training)의 유효 토큰(Valid Token)과 같은 적절한 가중치 부여 단위(Weighting Unit)에 따라 정규화되어야 한다.

전체 학습 배치 수가 설정된 누적 단계의 수로 나누어떨어지지 않는 경우 불완전한 누적 주기(Incomplete Accumulation Cycle)가 발생할 수 있다. 남아 있는 기울기는 적절하게 조정된 정규화 계수(Normalization Factor)를 사용하여 적용하거나 학습 정책(Training Policy)에 따라 의도적으로 폐기해야 한다. 이러한 조건을 무시하면 학습 샘플 손실(Lost Training Sample), 일관되지 않은 기울기 크기(Inconsistent Gradient Magnitude), 예상하지 못한 최적화기 갱신 횟수(Optimizer Update Count)가 발생할 수 있다.

체크포인트 관리(Checkpoint Management)는 마이크로 배치 진행 상태(Micro-Batch Progress)와 최적화기 갱신 진행 상태(Optimizer Update Progress)의 차이를 고려해야 한다. 완료된 누적 경계에서 체크포인트(Checkpoint)를 저장하면 부분적으로 누적된 기울기(Partially Accumulated Gradient)를 복원할 필요가 없으므로 복구(Recovery)가 단순해진다. 누적 주기 도중에 체크포인트를 생성하는 경우 정확한 학습 재개(Exact Training Continuation)를 위해 누적 기울기, 누적 카운터(Accumulation Counter), 난수 상태(Random State), 해당 데이터 파이프라인 위치(Data Pipeline Position)를 보존해야 할 수 있다.

기울기 누적은 메모리 효율성(Memory Efficiency)과 연산 처리량(Computational Throughput) 사이에 절충점(Trade-off)을 발생시킨다. 여러 개의 작은 마이크로 배치를 처리하는 것은 하나의 더 큰 물리적 배치(Physical Batch)를 처리하는 것보다 더 많은 커널 실행(Kernel Launch)과 순차 실행(Sequential Execution)을 요구할 수 있다. 기울기 누적은 기존 메모리 용량(Memory Capacity)을 초과하는 학습 구성을 가능하게 하지만, 본질적으로 연산 속도(Computational Speed)를 증가시키는 것은 아니며 가속기 활용률(Accelerator Utilization)을 감소시킬 수도 있다.

성능 프로파일링(Performance Profiling)은 최대 메모리 사용량(Peak Memory Consumption), 초당 처리 샘플 수(Samples per Second), 마이크로 배치 실행 시간(Micro-Batch Execution Time), 최적화기 갱신 소요 시간(Optimizer Update Duration), 분산 통신 오버헤드(Distributed Communication Overhead)와 같은 측정 항목을 사용하여 기울기 누적을 평가해야 한다. 비교 과정에서는 유효 배치 크기나 메모리 절감(Memory Saving)에만 의존하지 않고 수렴 동작(Convergence Behavior)과 목표 모델 품질(Target Model Quality)을 달성하는 데 필요한 시간도 고려해야 한다.

효과적인 기울기 누적 워크플로(Gradient Accumulation Workflow)는 검증된 기존 학습 구현(Conventional Training Implementation)에서 시작하여 메모리 제약과 최적화 요구사항(Optimization Requirement)에 따라 누적 기법을 도입한다. 마이크로 배치 구성(Micro-Batch Configuration), 손실 정규화, 동기화 경계(Synchronization Boundary), 혼합 정밀도(Mixed Precision), 학습률 스케줄링, 체크포인트 관리는 일관되게 유지되어야 한다. 궁극적인 목적은 불필요한 연산 복잡도(Computational Complexity)나 운영 복잡도(Operational Complexity)를 도입하지 않으면서 메모리 효율성, 수치적 신뢰성(Numerical Reliability), 확장성(Scalability)을 갖춘 학습을 구현하는 것이다.

## 09.06 Profiling GPU Utilization [w/Code]

![](images/image7.png){width="7.268055555555556in" height="7.268055555555556in"}

GPU 활용률 프로파일링(GPU Utilization Profiling)은 머신러닝 학습(Machine Learning Training)과 추론(Inference) 과정에서 그래픽 처리 장치(Graphics Processing Unit, GPU)가 얼마나 효과적으로 활용되는지를 분석하는 체계적인 과정이다. 여기에는 연산 활동(Computational Activity), 메모리 사용량(Memory Consumption), 데이터 이동(Data Movement), 실행 지연 시간(Execution Latency), 동기화 오버헤드(Synchronization Overhead)의 측정이 포함된다. 주요 목적은 성능 병목 현상(Performance Bottleneck)을 식별하고 모델 품질(Model Quality)을 저하시키지 않으면서 사용 가능한 연산 자원(Computational Resource)의 효율성을 향상시키는 것이다.

GPU 활용률(GPU Utilization)은 일반적으로 하나 이상의 연산 커널(Computational Kernel)이 GPU에서 실행되는 시간이 전체 샘플링 간격(Sampling Interval)에서 차지하는 비율을 나타낸다. 그러나 높은 활용률이 반드시 하드웨어가 최대 연산 용량(Maximum Computational Capacity)에 근접하여 동작하고 있음을 의미하지는 않는다. GPU는 전체 처리 장치(Processing Unit), 메모리 대역폭(Memory Bandwidth), 특수 산술 연산 기능(Specialized Arithmetic Capability)의 제한된 부분만 사용하면서도 지속적으로 활성 상태(Active State)를 유지할 수 있다.

효과적인 GPU 프로파일링(GPU Profiling)을 위해서는 장치 수준 모니터링(Device-Level Monitoring)과 상세 연산 분석(Detailed Computational Analysis)을 구분해야 한다. 장치 수준 모니터링은 활용률(Utilization), 메모리 사용량, 온도(Temperature), 전력 소비량(Power Consumption), 클록 주파수(Clock Frequency)에 대한 일반적인 정보를 제공한다. 상세 프로파일링(Detailed Profiling)은 학습 워크플로(Training Workflow) 내부의 개별 연산 커널, 메모리 전송(Memory Transfer), 실행 의존성(Execution Dependency), CPU와 GPU 연산 사이의 상호작용(Interaction)을 분석한다.

GPU 활용률은 메모리 활용률(Memory Utilization) 및 연산 처리량(Computational Throughput)과 함께 평가되어야 한다. 할당된 GPU 메모리(Allocated GPU Memory)는 모델 매개변수(Model Parameter), 활성화 값(Activation), 기울기(Gradient), 최적화기 상태(Optimizer State), 임시 버퍼(Temporary Buffer)가 점유하는 메모리의 양을 나타낸다. 반면 메모리 대역폭 활용률(Memory Bandwidth Utilization)은 메모리 하위 시스템(Memory Subsystem)을 통해 데이터가 얼마나 집중적으로 전송되는지를 나타낸다. 이러한 측정값은 가속기 성능(Accelerator Performance)의 서로 다른 측면을 표현한다.

NVIDIA 시스템 관리 인터페이스(NVIDIA System Management Interface)는 일반적으로 nvidia-smi를 통해 접근할 수 있으며, NVIDIA GPU 환경을 모니터링하기 위한 편리한 출발점을 제공한다. 이 인터페이스는 장치 활용률(Device Utilization), 메모리 사용량, 전력 사용량(Power Usage), 온도, 활성 연산 프로세스(Active Computational Process)를 보고한다. 주기적 샘플링(Periodic Sampling)을 통해 엔지니어는 학습 전반의 자원 활용 패턴(Resource Utilization Pattern)을 관찰하고 장시간의 GPU 비활성 상태(GPU Inactivity) 또는 과도한 메모리 사용량(Excessive Memory Consumption)을 식별할 수 있다.

샘플링 기반 모니터링(Sampling-Based Monitoring)은 짧은 연산 작업(Computational Operation)과 간헐적인 동기화 지연(Intermittent Synchronization Delay)을 정확하게 포착하지 못할 수 있다는 한계가 있다. 평균 활용률 측정값(Averaged Utilization Measurement)은 빈번한 유휴 구간(Idle Period)이나 비효율적인 커널 실행(Inefficient Kernel Execution)을 숨길 수 있다. 따라서 기존 장치 수준 모니터링으로 설명할 수 없는 성능 문제(Performance Issue)를 조사할 때는 상세 타임라인 프로파일링(Detailed Timeline Profiling)이 필요하다.

NVIDIA Nsight Systems는 CPU 활동(CPU Activity), GPU 커널 실행(GPU Kernel Execution), 메모리 전송, 통신 연산(Communication Operation)에 대한 시스템 전체 타임라인 분석(System-Wide Timeline Analysis)을 제공한다. 특히 연산 커널 사이의 지연(Delay), 비효율적인 호스트-장치 간 전송(Host-to-Device Transfer), 동기화 장벽(Synchronization Barrier)을 식별하는 데 유용하다. NVIDIA Nsight Compute는 개별 GPU 커널에 대한 상세 성능 지표(Detailed Performance Metric)를 제공함으로써 이러한 접근 방식을 보완한다.

스트리밍 멀티프로세서 점유율(Streaming Multiprocessor Occupancy)은 GPU 스트리밍 멀티프로세서(Streaming Multiprocessor, SM)가 지원하는 최대 워프(Warp) 수에 대한 활성 워프(Active Warp)의 비율을 나타낸다. 낮은 점유율(Low Occupancy)은 과도한 레지스터 사용량(Register Usage), 공유 메모리 요구사항(Shared Memory Requirement), 불충분한 병렬 워크로드(Parallel Workload)로 인해 발생할 수 있다. 그러나 실행 효율성(Execution Efficiency)은 명령어 처리량(Instruction Throughput)과 메모리 접근 동작(Memory Access Behavior)에도 의존하므로 점유율을 최대화한다고 해서 자동으로 성능이 최대화되는 것은 아니다.

GPU 워크로드(GPU Workload)는 일반적으로 연산 제한형(Compute-Bound), 메모리 제한형(Memory-Bound), 기타 실행 오버헤드(Execution Overhead)에 의해 제한되는 유형으로 구분할 수 있다. 연산 제한형 워크로드는 주로 산술 처리 용량(Arithmetic Processing Capacity)에 의해 제한되는 반면, 메모리 제한형 워크로드는 데이터 이동 속도(Data Movement Rate)에 의해 제한된다. 지배적인 제한 요소(Dominant Limitation)를 식별하면 엔지니어는 종합 활용률(Aggregate Utilization Percentage)에만 의존하지 않고 적절한 최적화 전략(Optimization Strategy)을 선택할 수 있다.

루프라인 성능 모델(Roofline Performance Model)은 메모리 대역폭과 산술 집약도(Arithmetic Intensity)에 대한 연산 처리량을 평가하기 위한 개념적 프레임워크(Conceptual Framework)를 제공한다. 산술 집약도는 전송된 데이터의 단위량당 수행되는 연산 작업의 수를 나타낸다. 측정된 성능(Measured Performance)을 이론적 하드웨어 한계(Theoretical Hardware Limit)와 비교하면 최적화 과정에서 산술 연산 실행(Arithmetic Execution)과 메모리 접근 효율성(Memory Access Efficiency) 중 어느 부분을 우선적으로 개선해야 하는지 결정할 수 있다.

데이터 로딩(Data Loading)은 GPU 학습 워크플로에서 빈번하게 발생하는 주요 병목 현상(Bottleneck)이다. 전처리(Preprocessing), 파일 접근(File Access), 디코딩(Decoding), 데이터 증강(Data Augmentation)이 학습 배치(Training Batch)를 충분히 빠르게 공급하지 못하면 GPU는 입력 데이터를 기다리면서 유휴 상태(Idle State)에 머무를 수 있다. 병렬 데이터 로딩(Parallel Data Loading), 사전 가져오기(Prefetching), 캐싱(Caching), 비동기 메모리 전송(Asynchronous Memory Transfer)은 파이프라인 처리량(Pipeline Throughput)을 향상시키고 가속기 데이터 공급 부족(Accelerator Starvation)을 줄일 수 있다.

PyTorch는 torch.profiler를 통해 통합 프로파일링 기능(Integrated Profiling Capability)을 제공하며, CPU 연산(CPU Operation), GPU 커널, 텐서 형태(Tensor Shape), 메모리 사용량에 대한 분석을 지원한다. 개발자는 초기화(Initialization), 웜업(Warmup), 활성 측정 구간(Active Measurement Period)을 구분하기 위해 프로파일링 스케줄(Profiling Schedule)을 구성할 수 있다. 기록된 실행 추적 정보(Recorded Trace)는 학습 루프(Training Loop) 내부에서 연산 비용이 높은 모델 작업(Expensive Model Operation), 비효율적인 데이터 전송(Inefficient Data Transfer), 과도한 동기화(Excessive Synchronization)를 식별하는 데 도움을 준다.

TensorFlow는 TensorBoard Profiler와 tf.profiler.experimental 인터페이스를 통해 프로파일링 기능(Profiling Capability)을 제공한다. 이러한 도구는 실행 타임라인(Execution Timeline), 입력 파이프라인 성능(Input Pipeline Performance), 장치 활용률, 연산 수준의 연산 비용(Operation-Level Computational Cost)에 대한 분석을 지원한다. 입력 파이프라인 분석(Input Pipeline Analysis)은 학습 성능(Training Performance)이 데이터 준비(Data Preparation)에 의해 제한되는지 또는 가속기 연산(Accelerator Computation)에 의해 제한되는지를 결정하는 데 특히 유용하다.

JAX는 jax.profiler를 통해 프로파일링 유틸리티(Profiling Utility)를 제공하여 개발자가 실행 추적 정보(Execution Trace)를 수집하고 컴파일된 연산 워크로드(Compiled Computational Workload)를 분석할 수 있도록 한다. JAX는 비동기 디스패치(Asynchronous Dispatch)를 지원하므로 Python 함수 실행 시간(Python Function Execution Time)만 측정하면 실제 장치 실행 시간(Device Execution Time)을 과소평가할 수 있다. 정확한 연산 벤치마킹(Computational Benchmarking)을 수행하려면 block_until_ready()를 사용한 적절한 동기화(Synchronization)가 필요하다.

그래프 컴파일(Graph Compilation) 또는 적시 컴파일(Just-In-Time Compilation, JIT)을 사용하는 프레임워크를 프로파일링할 때는 컴파일 오버헤드(Compilation Overhead)와 정상 상태 실행(Steady-State Execution)을 구분해야 한다. 초기 학습 반복(Initial Training Iteration)에는 그래프 추적(Graph Tracing), 커널 선택(Kernel Selection), 메모리 할당(Memory Allocation), 컴파일러 최적화(Compiler Optimization)가 포함될 수 있다. 따라서 대표성 있는 프로파일링(Representative Profiling)을 위해서는 안정적인 실행 조건(Stable Execution Condition)에서 측정값을 수집하기 전에 충분한 웜업 반복(Warmup Iteration)을 수행해야 한다.

배치 크기(Batch Size)는 GPU 활용률에 상당한 영향을 미친다. 일반적으로 더 큰 물리적 배치(Physical Batch)는 병렬 연산(Parallel Computation)을 수행할 수 있는 더 많은 기회를 제공하기 때문이다. 그러나 배치 크기를 증가시키면 활성화 메모리 요구사항(Activation Memory Requirement)도 증가하며 모델 수렴(Model Convergence)에 영향을 미칠 수 있다. 프로파일링은 연산 처리량, 사용 가능한 메모리 용량(Available Memory Capacity), 학습 과정의 통계적 요구사항(Statistical Requirement) 사이에서 균형을 이루는 배치 구성(Batch Configuration)을 식별해야 한다.

혼합 정밀도 학습(Mixed Precision Training)은 지원되는 연산이 특수 저정밀도 산술 연산 장치(Specialized Low-Precision Arithmetic Unit)를 통해 실행될 수 있도록 하여 GPU 활용률을 향상시킬 수 있다. FP16 및 BF16 워크플로를 프로파일링할 때는 텐서 코어 활동(Tensor Core Activity), 연산 처리량, 메모리 대역폭, 수치적 안정성(Numerical Stability)을 분석해야 한다. 실제 성능 향상(Performance Improvement)은 하드웨어 지원(Hardware Support), 텐서 차원(Tensor Dimension), 가속 가능한 연산(Acceleration-Eligible Operation)의 비율에 따라 달라진다.

기울기 누적(Gradient Accumulation)은 각 최적화기 갱신(Optimizer Update) 이전에 여러 마이크로 배치(Micro-Batch)가 처리되므로 추가적인 고려사항(Consideration)을 발생시킨다. 이러한 기법은 활성화 메모리 요구사항을 감소시키지만, 더 작은 물리적 배치는 GPU 커널 실행의 효율성을 저하시킬 수 있다. 프로파일링은 서로 다른 누적 구성(Accumulation Configuration)에 대해 유효 배치 처리량(Effective Batch Throughput), 커널 실행 오버헤드(Kernel Launch Overhead), 메모리 사용량, 최적화기 갱신 빈도(Optimizer Update Frequency)를 비교해야 한다.

분산 GPU 프로파일링(Distributed GPU Profiling)은 연산 활동과 장치 간 통신(Inter-Device Communication)을 모두 분석해야 한다. 전체 축소(All-Reduce), 전체 수집(All-Gather), 축소 분산(Reduce-Scatter)과 같은 집단 통신 연산(Collective Communication Operation)은 다중 GPU 학습(Multi-GPU Training)에서 상당한 실행 시간(Execution Time)을 소비할 수 있다. 통신 타임라인(Communication Timeline)은 기울기 동기화(Gradient Synchronization)가 역전파(Backward Propagation)와 효과적으로 중첩되는지 또는 가속기 비활성 구간(Accelerator Inactivity Period)을 발생시키는지를 보여준다.

부하 불균형(Load Imbalance)은 참여 GPU가 할당된 연산을 서로 다른 시점에 완료할 때 분산 학습 효율성(Distributed Training Efficiency)을 크게 감소시킬 수 있다. 더 빠른 장치는 상대적으로 느린 장치가 동기화 경계(Synchronization Boundary)에 도달할 때까지 유휴 상태로 대기할 수 있다. 장치별 프로파일링(Per-Device Profiling)은 분산 학습 환경(Distributed Training Environment) 전체에서 불균등한 데이터 분배(Uneven Data Distribution), 일관되지 않은 연산 워크로드(Inconsistent Computational Workload), 하드웨어 차이(Hardware Difference), 통신 병목 현상(Communication Bottleneck)을 식별하는 데 도움을 준다.

확장 효율성(Scaling Efficiency)은 단일 GPU(Single-GPU), 다중 GPU(Multi-GPU), 다중 노드(Multi-Node) 구성에서 측정된 처리량(Measured Throughput)을 비교하여 평가해야 한다. 가속기 수를 증가시키더라도 통신, 동기화, 데이터 분배(Data Distribution)에 따른 추가 비용(Additional Cost)이 발생하기 때문에 반드시 비례적인 성능 향상(Proportional Performance Improvement)이 이루어지는 것은 아니다. 실제 확장 효과(Scaling Benefit)와 구성 의존적 효과(Configuration-Dependent Effect)를 구분하기 위해서는 일관된 실험 조건(Consistent Experimental Condition)이 필수적이다.

전력 소비량(Power Consumption)과 열적 동작(Thermal Behavior) 역시 지속적인 GPU 성능(Sustained GPU Performance)에 영향을 미친다. 과도한 동작 온도(Operating Temperature), 전력 제한(Power Limit), 불충분한 냉각(Insufficient Cooling)은 클록 주파수와 연산 처리량을 감소시킬 수 있다. 장시간 학습(Extended Training) 동안 온도, 소비 전력(Power Draw), 클록 안정성(Clock Stability)을 모니터링하면 소프트웨어 수준의 비효율성(Software-Level Inefficiency)과 하드웨어 수준의 성능 제약(Hardware-Level Performance Constraint)을 구분할 수 있다.

프로파일링 자체도 이벤트 기록(Event Recording), 동기화, 메모리 추적(Memory Tracking), 실행 추적 정보 수집(Trace Collection)을 통해 연산 오버헤드(Computational Overhead)를 발생시킬 수 있다. 따라서 상세 프로파일링은 장시간의 학습 실험(Training Experiment) 전체에서 지속적으로 활성화하기보다는 대표적인 실행 구간(Representative Execution Interval)으로 제한해야 한다. 경량 모니터링(Lightweight Monitoring)은 정상적인 운영(Normal Operation) 중에 지속적으로 활성화할 수 있으며, 상세 프로파일링은 특정 성능 문제를 조사하는 집중적 성능 분석(Targeted Performance Investigation)에 활용해야 한다.

효과적인 GPU 프로파일링 워크플로(GPU Profiling Workflow)는 기준선 측정(Baseline Measurement)에서 시작하여 프레임워크 수준 분석(Framework-Level Analysis)과 하드웨어 수준 분석(Hardware-Level Analysis)을 통해 식별된 병목 현상을 점진적으로 조사한다. 최적화 변경사항(Optimization Change)은 처리량(Throughput), 지연 시간(Latency), 메모리 사용량, 확장 효율성, 모델 품질에 대한 일관된 측정값을 사용하여 독립적으로 평가되어야 한다. 궁극적인 목적은 단순히 보고된 GPU 활용률 수치를 최대화하는 것이 아니라 실질적으로 유용한 연산 성능(Useful Computational Performance)을 최대화하는 것이다.
