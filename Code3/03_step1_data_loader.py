#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Step 1: データ読み込みとGoogle Drive保存
段階的実行フレームワーク - Step 1
"""

import pandas as pd
import numpy as np
import pickle
import os
import matplotlib.pyplot as plt
import japanize_matplotlib
from google.colab import drive

# 日本語表示設定
plt.rcParams['font.family'] = ['DejaVu Sans', 'Hiragino Sans', 'Yu Gothic', 'Meiryo', 'Takao', 'IPAexGothic', 'IPAPGothic', 'VL PGothic', 'Noto Sans CJK JP']
plt.rcParams['axes.unicode_minus'] = False

class Step1DataLoader:
    """Step 1: データ読み込みクラス"""
    
    def __init__(self):
        self.base_path = "/content/drive/MyDrive/MDXQ"
        self.temp_path = "/content/drive/MyDrive/MDXQ/temp"
        self.train_df = None
        self.test_df = None
        
        print("=================================================================================")
        print("📂 Step 1: データ読み込みとGoogle Drive保存")
        print("=================================================================================")
        print(f"🏠 ベースパス: {self.base_path}")
        print(f"📁 一時保存パス: {self.temp_path}")
    
    def setup_directories(self):
        """ディレクトリセットアップ"""
        
        print("\n📁 ディレクトリセットアップ...")
        
        # Google Driveマウント
        drive.mount('/content/drive')
        
        # 一時保存ディレクトリ作成
        os.makedirs(self.temp_path, exist_ok=True)
        print(f"    ✅ 一時保存ディレクトリ作成: {self.temp_path}")
        
        return True
    
    def check_existing_data(self):
        """既存データの確認"""
        
        step1_file = os.path.join(self.temp_path, "01_data_loaded.pkl")
        
        if os.path.exists(step1_file):
            print(f"    📂 既存のStep 1データを発見: {step1_file}")
            return True
        else:
            print(f"    ⚠️ 既存のStep 1データが見つかりません")
            return False
    
    def load_data(self):
        """データ読み込み"""
        
        print("\n📂 データ読み込み開始...")
        
        try:
            # 訓練データ読み込み
            train_path = os.path.join(self.base_path, "train.csv")
            if not os.path.exists(train_path):
                print(f"    ❌ 訓練データが見つかりません: {train_path}")
                return False
            
            self.train_df = pd.read_csv(train_path)
            print(f"    ✅ 訓練データ: {self.train_df.shape}")
            
            # テストデータ読み込み
            test_path = os.path.join(self.base_path, "test.csv")
            if os.path.exists(test_path):
                self.test_df = pd.read_csv(test_path)
                print(f"    ✅ テストデータ: {self.test_df.shape}")
            else:
                print(f"    ⚠️ テストデータが見つかりません: {test_path}")
                self.test_df = None
            
            return True
            
        except Exception as e:
            print(f"    ❌ データ読み込みエラー: {e}")
            return False
    
    def save_step1_data(self):
        """Step 1データの保存"""
        
        print("\n💾 Step 1データ保存中...")
        
        try:
            step1_data = {
                'train_df': self.train_df,
                'test_df': self.test_df,
                'step': 1,
                'description': 'データ読み込み完了'
            }
            
            step1_file = os.path.join(self.temp_path, "01_data_loaded.pkl")
            
            with open(step1_file, 'wb') as f:
                pickle.dump(step1_data, f)
            
            print(f"    ✅ Step 1データ保存完了: {step1_file}")
            print(f"    📊 保存内容:")
            print(f"      - 訓練データ: {self.train_df.shape}")
            if self.test_df is not None:
                print(f"      - テストデータ: {self.test_df.shape}")
            else:
                print(f"      - テストデータ: なし")
            
            return True
            
        except Exception as e:
            print(f"    ❌ データ保存エラー: {e}")
            return False
    
    def load_step1_data(self):
        """Step 1データの読み込み"""
        
        print("\n📂 Step 1データ読み込み中...")
        
        try:
            step1_file = os.path.join(self.temp_path, "01_data_loaded.pkl")
            
            if not os.path.exists(step1_file):
                print(f"    ❌ Step 1データファイルが見つかりません: {step1_file}")
                return False
            
            with open(step1_file, 'rb') as f:
                step1_data = pickle.load(f)
            
            self.train_df = step1_data['train_df']
            self.test_df = step1_data['test_df']
            
            print(f"    ✅ Step 1データ読み込み完了")
            print(f"    📊 読み込み内容:")
            print(f"      - 訓練データ: {self.train_df.shape}")
            if self.test_df is not None:
                print(f"      - テストデータ: {self.test_df.shape}")
            else:
                print(f"      - テストデータ: なし")
            
            return True
            
        except Exception as e:
            print(f"    ❌ データ読み込みエラー: {e}")
            return False
    
    def execute_step1(self):
        """Step 1実行"""
        
        print("\n🚀 Step 1実行開始...")
        
        # ディレクトリセットアップ
        if not self.setup_directories():
            return False
        
        # 既存データ確認
        if self.check_existing_data():
            print("    🔄 既存データを使用してStep 1をスキップ")
            return self.load_step1_data()
        
        # データ読み込み
        if not self.load_data():
            return False
        
        # データ保存
        if not self.save_step1_data():
            return False
        
        print("\n✅ Step 1完了！")
        return True
    
    def get_data_summary(self):
        """データサマリー取得"""
        
        if self.train_df is None:
            print("    ❌ データが読み込まれていません")
            return None
        
        summary = {
            'train_shape': self.train_df.shape,
            'test_shape': self.test_df.shape if self.test_df is not None else None,
            'train_columns': list(self.train_df.columns),
            'test_columns': list(self.test_df.columns) if self.test_df is not None else None
        }
        
        print("\n📊 データサマリー:")
        print(f"    訓練データ: {summary['train_shape']}")
        if summary['test_shape']:
            print(f"    テストデータ: {summary['test_shape']}")
        print(f"    訓練データ列数: {len(summary['train_columns'])}")
        if summary['test_columns']:
            print(f"    テストデータ列数: {len(summary['test_columns'])}")
        
        return summary

def main():
    """メイン実行関数"""
    
    # Step 1実行クラス初期化
    step1_loader = Step1DataLoader()
    
    # Step 1実行
    if step1_loader.execute_step1():
        # データサマリー表示
        step1_loader.get_data_summary()
        
        print("\n=================================================================================")
        print("🎯 Step 1完了 - 次のステップに進む準備完了")
        print("=================================================================================")
        print("✅ 完了項目:")
        print("  📂 Google Driveディレクトリセットアップ")
        print("  📊 訓練データ・テストデータ読み込み")
        print("  💾 Step 1データのGoogle Drive保存")
        print("\n🎯 次のステップ:")
        print("  🔧 Step 2: 特徴量エンジニアリング")
    else:
        print("\n❌ Step 1実行失敗")

if __name__ == "__main__":
    main()
