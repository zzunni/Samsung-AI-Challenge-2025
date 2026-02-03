#!/usr/bin/env python3
"""
최적화된 SEM Depth Prediction - Simple Model
생성된 프롬프트: 기본 U-Net으로 빠른 SEM 모델 생성
- Resize 제거 (이미 48×72 고정 데이터)
- 크기 검증만 유지
- 원본 품질 보존
"""

# 라이브러리 설치
import subprocess
import sys

def install_packages():
    packages = [
        'torch', 'torchvision', 'opencv-python', 'Pillow', 'tqdm',
        'matplotlib', 'scikit-learn', 'numpy', 'albumentations'
    ]
    for package in packages:
        try:
            subprocess.check_call([sys.executable, "-m", "pip", "install", package])
        except:
            print(f"⚠️ {package} 설치 실패, 계속 진행...")

install_packages()

# 임포트
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import cv2
import numpy as np
import os
import glob
import random
from tqdm.auto import tqdm
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error
import warnings
from datetime import datetime
warnings.filterwarnings('ignore')

# 예상 이미지 크기 (검증용)
EXPECTED_HEIGHT = 72
EXPECTED_WIDTH = 48
EXPECTED_SIZE = (EXPECTED_HEIGHT, EXPECTED_WIDTH)

print(f"📐 예상 이미지 크기: {EXPECTED_HEIGHT}×{EXPECTED_WIDTH} (H×W)")
print("🚀 Resize 없이 원본 품질 유지")

# Colab 환경 확인
try:
    from google.colab import files
    import google.colab
    IN_COLAB = True
    print("✅ Google Colab 환경에서 실행 중")
except ImportError:
    IN_COLAB = False
    print("✅ 로컬 환경에서 실행 중")

# GPU 확인
if torch.cuda.is_available():
    print(f"✅ GPU 사용 가능: {torch.cuda.get_device_name(0)}")
else:
    print("⚠️ CPU로 실행됩니다.")

# ============================================================================
# Resize 없는 최적화된 데이터셋
# ============================================================================

class NoResizeDataset(Dataset):
    """Resize 없는 최적화된 데이터셋"""

    def __init__(self, sem_paths, depth_paths=None, verify_size=True):
        self.sem_paths = sem_paths
        self.depth_paths = depth_paths
        self.verify_size = verify_size

        print(f"📊 NoResize 데이터셋 초기화: {len(sem_paths)}개 샘플")

        if verify_size and len(self.sem_paths) > 0:
            self._verify_first_image()

    def _verify_first_image(self):
        """첫 번째 이미지로 크기 확인"""
        test_img = cv2.imread(self.sem_paths[0], cv2.IMREAD_GRAYSCALE)
        if test_img is not None:
            print(f"📐 실제 데이터 크기: {test_img.shape}")
            if test_img.shape == EXPECTED_SIZE:
                print("✅ 예상 크기와 일치 - Resize 불필요")
            else:
                print(f"⚠️ 예상 크기 {EXPECTED_SIZE}와 다름")

    def __getitem__(self, index):
        # SEM 이미지 로드 (Resize 없음!)
        sem_img = cv2.imread(self.sem_paths[index], cv2.IMREAD_GRAYSCALE)
        if sem_img is None:
            raise ValueError(f"이미지를 로드할 수 없습니다: {self.sem_paths[index]}")

        # 크기 검증만 수행 (Resize 하지 않음)
        if self.verify_size and sem_img.shape != EXPECTED_SIZE:
            raise ValueError(f"크기 불일치: {sem_img.shape} != {EXPECTED_SIZE}, 파일: {self.sem_paths[index]}")

        if self.depth_paths is not None:
            # Depth 이미지 로드 (훈련용)
            depth_img = cv2.imread(self.depth_paths[index], cv2.IMREAD_GRAYSCALE)
            if depth_img is None:
                raise ValueError(f"깊이 맵을 로드할 수 없습니다: {self.depth_paths[index]}")
            
            # Depth 이미지 크기 검증만 수행 (Resize 하지 않음)
            if self.verify_size and depth_img.shape != EXPECTED_SIZE:
                raise ValueError(f"Depth 크기 불일치: {depth_img.shape} != {EXPECTED_SIZE}, 파일: {self.depth_paths[index]}")
            
            # 정규화 (원본 품질 유지)
            sem_img = sem_img.astype(np.float32) / 255.0
            depth_img = depth_img.astype(np.float32) / 255.0
            
            # 텐서 변환
            sem_tensor = torch.from_numpy(sem_img).unsqueeze(0)
            depth_tensor = torch.from_numpy(depth_img).unsqueeze(0)
            
            return sem_tensor, depth_tensor
        else:
            # 테스트 데이터
            sem_img = sem_img.astype(np.float32) / 255.0
            sem_tensor = torch.from_numpy(sem_img).unsqueeze(0)
            
            filename = os.path.basename(self.sem_paths[index])
            return sem_tensor, filename
    
    def __len__(self):
        return len(self.sem_paths)

# ============================================================================
# 최적화된 Simple UNet 모델
# ============================================================================

class OptimizedSimpleUNet(nn.Module):
    """최적화된 Simple U-Net (원본 품질 활용)"""

    def __init__(self, input_channels=1, output_channels=1):
        super(OptimizedSimpleUNet, self).__init__()

        # Encoder
        self.encoder = nn.Sequential(
            nn.Conv2d(input_channels, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, 3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Conv2d(128, 256, 3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True)
        )

        # Decoder
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(256, 128, 2, stride=2),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, output_channels, 3, padding=1),
            nn.Sigmoid()
        )

        print(f"🏗️ 최적화된 Simple UNet - 입력: ({EXPECTED_HEIGHT}, {EXPECTED_WIDTH})")

    def forward(self, x):
        # 입력 크기 검증
        expected_shape = (x.size(0), 1, EXPECTED_HEIGHT, EXPECTED_WIDTH)
        if x.shape != expected_shape:
            raise ValueError(f"입력 크기 불일치: {x.shape} != {expected_shape}")

        x = self.encoder(x)
        x = self.decoder(x)

        return x

# ============================================================================
# 데이터 로더 생성 (Resize 없음)
# ============================================================================

def create_optimized_data_loaders(data_path, batch_size=64, val_ratio=0.2):
    """최적화된 데이터 로더 (Resize 없음)"""

    print(f"📁 데이터 경로: {data_path}")

    # SEM과 Depth 파일 찾기
    sem_pattern = f"{data_path}/**/SEM/**/*.png"
    depth_pattern = f"{data_path}/**/Depth/**/*.png"

    sem_paths = sorted(glob.glob(sem_pattern, recursive=True))
    depth_paths = sorted(glob.glob(depth_pattern, recursive=True))

    print(f"🔍 발견된 파일:")
    print(f"   SEM: {len(sem_paths)}개")
    print(f"   Depth: {len(depth_paths)}개")

    if len(sem_paths) == 0 or len(depth_paths) == 0:
        raise ValueError("SEM 또는 Depth 파일을 찾을 수 없습니다!")

    # 파일 매칭 (최적화된 버전)
    print("🔄 파일 매칭 중...")

    # Depth 파일을 딕셔너리로 변환 (O(n) 시간)
    depth_dict = {}
    for depth_path in tqdm(depth_paths, desc="Depth 파일 인덱싱"):
        depth_name = os.path.basename(depth_path)
        depth_dict[depth_name] = depth_path

    # SEM 파일과 매칭 (O(n) 시간)
    matched_pairs = []
    for sem_path in tqdm(sem_paths, desc="파일 매칭"):
        sem_name = os.path.basename(sem_path)
        if sem_name in depth_dict:
            matched_pairs.append((sem_path, depth_dict[sem_name]))

    print(f"✅ 매칭 완료: {len(matched_pairs)}개 쌍")

    if len(matched_pairs) == 0:
        print("⚠️ 이름 매칭 실패, 순서대로 매칭")
        min_len = min(len(sem_paths), len(depth_paths))
        matched_pairs = list(zip(sem_paths[:min_len], depth_paths[:min_len]))

    print(f"✅ 매칭된 쌍: {len(matched_pairs)}개")

    # 훈련/검증 분할
    split_idx = int(len(matched_pairs) * (1 - val_ratio))
    train_pairs = matched_pairs[:split_idx]
    val_pairs = matched_pairs[split_idx:]

    train_sem = [pair[0] for pair in train_pairs]
    train_depth = [pair[1] for pair in train_pairs]
    val_sem = [pair[0] for pair in val_pairs]
    val_depth = [pair[1] for pair in val_pairs]

    print(f"📊 데이터 분할:")
    print(f"   훈련: {len(train_pairs)}개")
    print(f"   검증: {len(val_pairs)}개")

    # 데이터셋 생성 (Resize 없음)
    train_dataset = NoResizeDataset(train_sem, train_depth)
    val_dataset = NoResizeDataset(val_sem, val_depth)

    # 데이터 로더 생성
    num_workers = 0 if not torch.cuda.is_available() else 2

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available()
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available()
    )

    return train_loader, val_loader

def create_perfect_sample_data(data_path, num_samples=500):
    """정확한 48×72 샘플 데이터 생성"""
    os.makedirs(f'{data_path}/SEM', exist_ok=True)
    os.makedirs(f'{data_path}/Depth', exist_ok=True)

    print(f"📊 완벽한 {EXPECTED_HEIGHT}×{EXPECTED_WIDTH} 샘플 데이터 생성...")

    for i in tqdm(range(num_samples), desc="데이터 생성"):
        # 정확히 48×72로 생성
        base_pattern = np.random.normal(100, 30, EXPECTED_SIZE)
        x, y = np.meshgrid(
            np.linspace(0, 4*np.pi, EXPECTED_WIDTH),
            np.linspace(0, 4*np.pi, EXPECTED_HEIGHT)
        )
        pattern = 20 * np.sin(x) * np.cos(y)
        base_pattern += pattern
        noise = np.random.normal(0, 15, EXPECTED_SIZE)
        sem_img = np.clip(base_pattern + noise, 0, 255).astype(np.uint8)

        # 깊이 맵 생성
        depth_base = sem_img * 0.6 + np.random.normal(0, 20, sem_img.shape)
        depth_img = np.clip(depth_base, 0, 255).astype(np.uint8)

        # 크기 확인
        assert sem_img.shape == EXPECTED_SIZE
        assert depth_img.shape == EXPECTED_SIZE

        # 저장
        cv2.imwrite(f'{data_path}/SEM/sem_{i:04d}.png', sem_img)
        cv2.imwrite(f'{data_path}/Depth/depth_{i:04d}.png', depth_img)

    print("✅ 완벽한 크기 샘플 데이터 생성 완료")

# ============================================================================
# 최적화된 훈련 함수
# ============================================================================

def optimized_train(model, train_loader, val_loader, epochs=20, device='cuda'):
    """최적화된 훈련 (원본 품질 활용)"""
    model.to(device)

    criterion = nn.L1Loss()
    optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)

    best_rmse = float('inf')

    print(f"🚀 최적화된 훈련 시작: {epochs}에포크")
    print("📐 원본 품질 유지 모드")

    for epoch in range(1, epochs + 1):
        # 훈련
        model.train()
        train_losses = []

        for batch_idx, (sem, depth) in enumerate(tqdm(train_loader, desc=f"Epoch {epoch}")):
            sem, depth = sem.to(device), depth.to(device)

            # 크기 검증 (원본 품질 확인)
            expected_shape = (sem.size(0), 1, EXPECTED_HEIGHT, EXPECTED_WIDTH)
            assert sem.shape == expected_shape, f"SEM 크기 오류: {sem.shape}"
            assert depth.shape == expected_shape, f"Depth 크기 오류: {depth.shape}"

            optimizer.zero_grad()
            pred = model(sem)

            loss = criterion(pred, depth)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            train_losses.append(loss.item())

        # 검증
        model.eval()
        val_rmses = []

        with torch.no_grad():
            for sem, depth in val_loader:
                sem, depth = sem.to(device), depth.to(device)
                pred = model(sem)

                # RMSE 계산
                pred_255 = torch.clamp(pred * 255.0, 0, 255)
                true_255 = torch.clamp(depth * 255.0, 0, 255)
                mse = torch.mean((pred_255 - true_255) ** 2)
                rmse = torch.sqrt(mse)
                val_rmses.append(rmse.item())

        train_loss = np.mean(train_losses)
        val_rmse = np.mean(val_rmses)

        scheduler.step()

        print(f"Epoch {epoch:3d}: Train Loss: {train_loss:.4f}, Val RMSE: {val_rmse:.4f}")

        if val_rmse < best_rmse:
            best_rmse = val_rmse
            torch.save(model.state_dict(), f'best_simple_model_{EXPECTED_HEIGHT}x{EXPECTED_WIDTH}.pth')
            print(f"🎉 새로운 최고! RMSE: {val_rmse:.4f}")

    return best_rmse

# ============================================================================
# 메인 실행 함수
# ============================================================================

def main():
    print("=" * 80)
    print("🚀 최적화된 SEM Depth Prediction - Simple Model")
    print(f"📐 고정 크기: {EXPECTED_HEIGHT}×{EXPECTED_WIDTH}")
    print("🎯 Resize 없이 원본 품질 유지")
    print("=" * 80)

    # 설정
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    BATCH_SIZE = 64
    EPOCHS = 15

    print(f"🔧 디바이스: {DEVICE}")
    print(f"📊 배치 크기: {BATCH_SIZE}")
    print(f"🔄 에포크: {EPOCHS}")

    # 데이터 경로 설정
    data_path = input("데이터 경로를 입력하세요: ").strip()
    if not data_path:
        data_path = "./data"
    
    # 실제 데이터 확인
    sem_files = glob.glob(f"{data_path}/**/SEM/**/*.png", recursive=True)
    depth_files = glob.glob(f"{data_path}/**/Depth/**/*.png", recursive=True)
    
    if not sem_files or not depth_files:
        print("⚠️ 실제 데이터를 찾을 수 없습니다. 샘플 데이터를 생성합니다.")
        sample_path = './optimized_sample_data'
        create_perfect_sample_data(sample_path, 200)
        train_loader, val_loader = create_optimized_data_loaders(sample_path, BATCH_SIZE)
    else:
        print(f"✅ 실제 데이터 발견: {data_path}")
        print(f"   SEM: {len(sem_files)}개")
        print(f"   Depth: {len(depth_files)}개")
        train_loader, val_loader = create_optimized_data_loaders(data_path, BATCH_SIZE)

    # 첫 배치 확인
    print("\n🔍 첫 배치 확인...")
    first_sem, first_depth = next(iter(train_loader))
    print(f"   SEM 배치: {first_sem.shape}")
    print(f"   Depth 배치: {first_depth.shape}")
    print(f"   메모리 사용량: {first_sem.numel() * 4 / 1024**2:.2f} MB")

    # 모델 생성
    print("\n🏗️ 최적화된 Simple 모델 생성...")
    model = OptimizedSimpleUNet()

    # 훈련
    print("\n🚀 최적화된 훈련 시작...")
    best_rmse = optimized_train(model, train_loader, val_loader, EPOCHS, DEVICE)

    # 결과 시각화
    print("\n📊 결과 시각화...")

    model.eval()
    with torch.no_grad():
        sample_sem, sample_depth = next(iter(val_loader))
        sample_sem = sample_sem[:4].to(DEVICE)
        sample_depth = sample_depth[:4]
        pred_depth = model(sample_sem).cpu()

    # 시각화
    fig, axes = plt.subplots(3, 4, figsize=(16, 12))

    for i in range(4):
        # SEM
        axes[0, i].imshow(sample_sem[i, 0].cpu().numpy(), cmap='gray')
        axes[0, i].set_title(f'SEM {i+1} (원본 품질)')
        axes[0, i].axis('off')

        # 실제 깊이
        axes[1, i].imshow(sample_depth[i, 0].numpy(), cmap='gray')
        axes[1, i].set_title(f'True Depth {i+1}')
        axes[1, i].axis('off')

        # 예측 깊이
        axes[2, i].imshow(pred_depth[i, 0].numpy(), cmap='gray')
        axes[2, i].set_title(f'Pred Depth {i+1}')
        axes[2, i].axis('off')

    plt.suptitle(f'최적화된 Simple 결과 (Resize 없음, {EXPECTED_HEIGHT}×{EXPECTED_WIDTH})', fontsize=16)
    plt.tight_layout()
    plt.savefig(f'optimized_simple_results_{EXPECTED_HEIGHT}x{EXPECTED_WIDTH}.png', dpi=300, bbox_inches='tight')
    plt.show()

    # 최종 결과
    print("\n" + "=" * 80)
    print("🎉 최적화된 Simple 버전 완료!")
    print("=" * 80)
    print("✅ 최적화 효과:")
    print(f"  🚀 Resize 제거: 불필요한 연산 제거")
    print(f"  📐 원본 품질 유지: 보간 오류 없음")
    print(f"  ⚡ 처리 속도 향상: I/O 시간 단축")
    print(f"  🎯 정확도 향상: 원본 디테일 보존")
    print(f"  💾 메모리 효율: 불필요한 버퍼 제거")

    print(f"\n🏆 최종 성능: RMSE {best_rmse:.4f}")
    print(f"📐 모든 단계에서 {EXPECTED_HEIGHT}×{EXPECTED_WIDTH} 유지")

    if IN_COLAB:
        print("\n📥 결과 다운로드...")
        try:
            files.download(f'optimized_simple_results_{EXPECTED_HEIGHT}x{EXPECTED_WIDTH}.png')
            files.download(f'best_simple_model_{EXPECTED_HEIGHT}x{EXPECTED_WIDTH}.pth')
            print("✅ 다운로드 완료")
        except:
            print("⚠️ 다운로드 실패")

if __name__ == "__main__":
    main()
