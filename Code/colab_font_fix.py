# -*- coding: utf-8 -*-
"""
Google Colaboratory専用 日本語フォント設定
文字化け問題を完全解決するスクリプト

使用方法:
1. このコードをGoogle Colabのセルにコピー&ペースト
2. 実行
3. その後、他のスクリプトを実行
"""

import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import subprocess
import os
import sys

print("=== Google Colaboratory 日本語フォント設定開始 ===")

# 1. 日本語フォントのインストール
print("1. 日本語フォントをインストール中...")

# システムの更新
subprocess.run(['apt-get', 'update'], check=True)

# IPAフォントのインストール
subprocess.run(['apt-get', 'install', '-y', 'fonts-ipafont', 'fonts-ipafont-gothic', 'fonts-ipafont-mincho'], check=True)

# Noto CJKフォントのインストール
subprocess.run(['apt-get', 'install', '-y', 'fonts-noto-cjk'], check=True)

print("フォントインストール完了")

# 2. フォントキャッシュの更新
print("2. フォントキャッシュを更新中...")
fm._rebuild()
print("フォントキャッシュ更新完了")

# 3. matplotlibの設定
print("3. matplotlibの設定を更新中...")

# 日本語フォントの設定
plt.rcParams['font.family'] = ['IPAexGothic', 'IPAPGothic', 'Noto Sans CJK JP', 'DejaVu Sans', 'sans-serif']
plt.rcParams['font.size'] = 12
plt.rcParams['axes.unicode_minus'] = False  # マイナス記号の文字化け防止

print("matplotlib設定完了")

# 4. 利用可能な日本語フォントの確認
print("4. 利用可能な日本語フォントを確認中...")
japanese_fonts = []

for font in fm.findSystemFonts():
    try:
        font_prop = fm.FontProperties(fname=font)
        font_name = font_prop.get_name()
        
        # 日本語フォントの判定
        if any(jp_keyword in font_name.lower() for jp_keyword in [
            'ipagothic', 'ipamincho', 'noto sans cjk', 'noto serif cjk'
        ]):
            japanese_fonts.append(font_name)
            print(f"  発見: {font_name}")
    except:
        continue

print(f"日本語フォント数: {len(japanese_fonts)}")

# 5. 日本語表示テスト
print("5. 日本語表示テストを実行中...")

# テスト用のグラフを作成
fig, ax = plt.subplots(figsize=(10, 6))

# 日本語のタイトルとラベル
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

print("=== 日本語フォント設定完了 ===")
print("これで他のスクリプトを実行できます。")

# 6. 設定確認
print("\n=== 現在の設定 ===")
print(f"フォントファミリー: {plt.rcParams['font.family']}")
print(f"フォントサイズ: {plt.rcParams['font.size']}")
print(f"Unicode minus: {plt.rcParams['axes.unicode_minus']}")

print("\n=== 設定完了 ===")
print("他のスクリプトを実行する準備が整いました。")
