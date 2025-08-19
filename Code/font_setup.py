# -*- coding: utf-8 -*-
"""
日本語フォント設定用スクリプト
Google Colaboratoryでの日本語表示問題を解決

使用方法:
1. このファイルをGoogle Colabにアップロード
2. 実行して日本語フォントを設定
3. 他のスクリプトを実行
"""

import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import subprocess
import os
import sys

def setup_japanese_fonts():
    """
    Google Colaboratoryで日本語フォントを設定する関数
    """
    print("=== 日本語フォント設定開始 ===")
    
    # 1. 日本語フォントのインストール
    print("1. 日本語フォントをインストール中...")
    try:
        # IPAフォントのインストール
        subprocess.run(['apt-get', 'update'], check=True)
        subprocess.run(['apt-get', 'install', '-y', 'fonts-ipafont', 'fonts-ipafont-gothic', 'fonts-ipafont-mincho'], check=True)
        print("IPAフォントのインストール完了")
    except Exception as e:
        print(f"IPAフォントのインストールでエラー: {e}")
    
    try:
        # Notoフォントのインストール
        subprocess.run(['apt-get', 'install', '-y', 'fonts-noto-cjk'], check=True)
        print("Noto CJKフォントのインストール完了")
    except Exception as e:
        print(f"Noto CJKフォントのインストールでエラー: {e}")
    
    # 2. フォントキャッシュの更新
    print("2. フォントキャッシュを更新中...")
    try:
        fm._rebuild()
        print("フォントキャッシュの更新完了")
    except Exception as e:
        print(f"フォントキャッシュの更新でエラー: {e}")
    
    # 3. 利用可能な日本語フォントの確認
    print("3. 利用可能な日本語フォントを確認中...")
    japanese_fonts = []
    
    for font in fm.findSystemFonts():
        try:
            font_prop = fm.FontProperties(fname=font)
            font_name = font_prop.get_name()
            
            # 日本語フォントの判定
            if any(jp_keyword in font_name.lower() for jp_keyword in [
                'hiragino', 'yu gothic', 'meiryo', 'takao', 'ipagothic', 'ipamincho', 
                'noto sans cjk', 'noto serif cjk', 'source han', 'droid sans'
            ]):
                japanese_fonts.append(font_name)
                print(f"  発見: {font_name} ({font})")
        except:
            continue
    
    # 4. matplotlibの設定
    print("4. matplotlibの設定を更新中...")
    
    if japanese_fonts:
        # 日本語フォントが見つかった場合
        primary_font = japanese_fonts[0]
        plt.rcParams['font.family'] = [primary_font, 'DejaVu Sans', 'sans-serif']
        print(f"プライマリフォント: {primary_font}")
    else:
        # 日本語フォントが見つからない場合
        plt.rcParams['font.family'] = ['DejaVu Sans', 'sans-serif']
        print("日本語フォントが見つかりません。英語表示で実行します。")
    
    # フォントサイズの設定
    plt.rcParams['font.size'] = 12
    plt.rcParams['axes.unicode_minus'] = False  # マイナス記号の文字化け防止
    
    print("=== 日本語フォント設定完了 ===")
    
    return len(japanese_fonts) > 0

def test_japanese_display():
    """
    日本語表示のテスト
    """
    print("=== 日本語表示テスト ===")
    
    # テスト用のグラフを作成
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # 日本語のタイトルとラベル
    ax.set_title('日本語表示テスト - グラフタイトル')
    ax.set_xlabel('横軸ラベル (X軸)')
    ax.set_ylabel('縦軸ラベル (Y軸)')
    
    # サンプルデータ
    x = [1, 2, 3, 4, 5]
    y = [2, 4, 1, 5, 3]
    
    ax.plot(x, y, 'o-', label='データ系列')
    ax.legend(loc='upper left')
    ax.grid(True)
    
    plt.tight_layout()
    plt.show()
    
    print("日本語表示テスト完了")

def get_font_info():
    """
    現在のフォント設定情報を表示
    """
    print("=== 現在のフォント設定 ===")
    print(f"フォントファミリー: {plt.rcParams['font.family']}")
    print(f"フォントサイズ: {plt.rcParams['font.size']}")
    print(f"Unicode minus: {plt.rcParams['axes.unicode_minus']}")

if __name__ == "__main__":
    # 日本語フォントの設定
    success = setup_japanese_fonts()
    
    # フォント情報の表示
    get_font_info()
    
    # 日本語表示テスト
    if success:
        test_japanese_display()
    else:
        print("日本語フォントの設定に失敗しました。英語表示で続行します。")
    
    print("\n=== 設定完了 ===")
    print("他のスクリプトを実行する準備が整いました。")
