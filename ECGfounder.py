# -*- coding: utf-8 -*-
import os, numpy as np, pandas as pd, torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm
from net1d import Net1D

# ===== 你的 1-lead 載入函式（原樣保留） =====
def ft_1lead_ECGFounder(device, pth, n_classes, linear_prob=False):
    model = Net1D(
        in_channels=1,
        base_filters=64,
        ratio=1,
        filter_list=[64,160,160,400,400,1024,1024],
        m_blocks_list=[2,2,2,3,3,4,4],
        kernel_size=16,
        stride=2,
        groups_width=16,
        verbose=False,
        use_bn=False,
        use_do=False,
        n_classes=n_classes
    )
    checkpoint = torch.load(pth, map_location=device)
    state_dict = checkpoint['state_dict']
    state_dict = {k: v for k, v in state_dict.items() if not k.startswith('dense.')}
    model.load_state_dict(state_dict, strict=False)

    # 分類頭雖然會被建好，但我們不會用到它
    model.dense = nn.Linear(model.dense.in_features, n_classes).to(device)

    if linear_prob:
        for name, param in model.named_parameters():
            if 'dense' not in name:
                param.requires_grad = False

    model.to(device)
    return model

# ===== 包裝 forward：只回傳 dense 前的特徵（沿用你「用這套」的寫法） =====
class FeatureExtractor(nn.Module):
    def __init__(self, backbone):
        super().__init__()
        self.backbone = backbone
    def forward(self, x):
        # 依賴 Net1D 的 extract_features()，回傳 dense 前的 embedding
        feats = self.backbone.extract_features(x)
        # 若回傳不是 [B, D]，這裡攤平成 [B, D]
        if feats.dim() > 2:
            feats = torch.flatten(feats, 1)
        return feats

# ===== 迭代整包資料，輸出 index + features =====
@torch.no_grad()
def extract_all_features(feature_model, dataloader, device, out_csv, target_dim=None):
    feature_model.eval()
    feats_list = []
    for batch in tqdm(dataloader, desc=f"Extracting features -> {os.path.basename(out_csv)}"):
        if isinstance(batch, (list, tuple)):
            x = batch[0]         # 只要訊號；不拿 label
        else:
            x = batch
        x = x.to(device)
        f = feature_model(x)     # [B, D]
        # 若需要固定 150 維（可選）
        if target_dim is not None:
            f = f[:, :target_dim] if f.size(1) >= target_dim else \
                torch.cat([f, f.new_zeros(f.size(0), target_dim - f.size(1))], dim=1)
        feats_list.append(f.cpu())

    feats = torch.cat(feats_list, dim=0).numpy()    # [N, D] 或 [N, 150]
    cols = [f"feat_{i}" for i in range(feats.shape[1])]
    df_out = pd.DataFrame(feats, columns=cols)
    df_out.insert(0, "index", np.arange(len(df_out)))
    os.makedirs(os.path.dirname(out_csv) or ".", exist_ok=True)
    df_out.to_csv(out_csv, index=False, float_format="%.6f")
    print(f"✅ Saved: {out_csv}  shape={feats.shape}")

# ===== 主程式：把整包資料餵進去就好 =====
if __name__ == "__main__":
    # ---- 你自己的路徑/資料集設定 ----
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    pth = "./checkpoint/1_lead_ECGFounder.pth"
    df_label_path = "./csv/LVEF.csv"
    ecg_path = "your_path/mimic-iv-ecg-diagnostic-electrocardiogram-matched-subset-1.0/"
    saved_dir = "./res/eval"
    out_csv = os.path.join(saved_dir, "features_all_predense.csv")

    # 這裡用你原本的 Dataset（不做切分、整包輸入）
    # 確保 __getitem__ 回傳 (signal, label) 或 (signal, label, *)
    from your_dataset_module import LVEF_1lead_cls_Dataset  # <-- 改成你實際的匯入
    df_all = pd.read_csv(df_label_path)
    dataset_all = LVEF_1lead_cls_Dataset(ecg_path=ecg_path, labels_df=df_all)
    loader_all = DataLoader(dataset_all, batch_size=256, num_workers=40, shuffle=False, pin_memory=True)

    # 載入模型（n_classes 隨意，因為不會用到 dense；但需要給個數字）
    n_classes = 1
    backbone = ft_1lead_ECGFounder(device, pth, n_classes, linear_prob=False)
    feature_model = FeatureExtractor(backbone).to(device)

    # 抽完整包特徵；若你要固定 150 維，就把 target_dim=150；若不要固定就設 None
    extract_all_features(feature_model, loader_all, device, out_csv, target_dim=150)
