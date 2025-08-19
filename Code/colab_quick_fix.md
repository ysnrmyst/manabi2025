# Google Colaboratory 日本語フォント設定 - クイックフィックス

## 🚨 文字化け問題の解決方法

### Step 1: 最初のセルで以下を実行

```python
# 日本語フォント設定（最初に実行）
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import subprocess

print("=== 日本語フォント設定開始 ===")

# フォントインストール
!apt-get update
!apt-get install -y fonts-ipafont fonts-ipafont-gothic fonts-ipafont-mincho
!apt-get install -y fonts-noto-cjk

# フォントキャッシュ更新
fm._rebuild()

# matplotlib設定
plt.rcParams['font.family'] = ['IPAexGothic', 'IPAPGothic', 'Noto Sans CJK JP', 'DejaVu Sans', 'sans-serif']
plt.rcParams['font.size'] = 12
plt.rcParams['axes.unicode_minus'] = False

print("=== 日本語フォント設定完了 ===")
```

### Step 2: テスト用のセルで以下を実行

```python
# 日本語表示テスト
import matplotlib.pyplot as plt
import numpy as np

# テスト用グラフ
fig, ax = plt.subplots(figsize=(10, 6))

# 日本語タイトルとラベル
ax.set_title('日本語表示テスト - グラフタイトル', fontsize=14)
ax.set_xlabel('横軸ラベル (X軸)', fontsize=12)
ax.set_ylabel('縦軸ラベル (Y軸)', fontsize=12)

# サンプルデータ
x = [1, 2, 3, 4, 5]
y = [2, 4, 1, 5, 3]

ax.plot(x, y, 'o-', label='データ系列', linewidth=2, markersize=8)
ax.legend(loc='upper left', fontsize=12)
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

print("日本語表示テスト完了")
```

### Step 3: その後、通常のスクリプトを実行

```python
# 01_data_exploration.py の内容をコピー&ペーストして実行
```

## 🔧 トラブルシューティング

### 問題1: フォントインストールでエラー
```python
# 代替方法
!pip install japanize-matplotlib
import japanize_matplotlib
```

### 問題2: まだ文字化けする
```python
# 手動フォント設定
plt.rcParams['font.family'] = ['DejaVu Sans', 'sans-serif']
plt.rcParams['axes.unicode_minus'] = False
```

### 問題3: セッションが切れた
```python
# セッション再開後に再実行
!apt-get install -y fonts-ipafont
fm._rebuild()
plt.rcParams['font.family'] = ['IPAexGothic', 'DejaVu Sans']
```

## 📝 注意事項

1. **最初に実行**: 必ず他のスクリプトより前に実行してください
2. **セッション管理**: Colabのセッションが切れた場合は再実行が必要
3. **GPU使用時**: GPUランタイムでも動作します
4. **実行時間**: フォントインストールに数分かかる場合があります

## ✅ 成功の確認

日本語表示テストで以下が正しく表示されれば成功です：
- グラフタイトル: 「日本語表示テスト - グラフタイトル」
- 軸ラベル: 「横軸ラベル (X軸)」「縦軸ラベル (Y軸)」
- 凡例: 「データ系列」
