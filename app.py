import os
import cv2
import requests
from dotenv import load_dotenv

load_dotenv()
PREDICTION_URL = os.getenv("PREDICTION_URL")
PREDICTION_KEY = os.getenv("PREDICTION_KEY")
# print(PREDICTION_URL)
# print(PREDICTION_KEY)

if not PREDICTION_URL or not PREDICTION_KEY:
    print(".envファイルの設定がされていません")
    exit()


headers = {"Prediction-Key": PREDICTION_KEY, "Content-Type": "application/octet-stream"}

# テスト用の画像のパス
image_path = "images/WIN_20260219_18_52_17_Pro.jpg"

with open(image_path, "rb") as f:
    data = f.read()


response = requests.post(PREDICTION_URL, headers=headers, data=data)

# print(response)
# print(response.text)

# Json形式にパース
result = response.json()

# 画像を読み取り
img = cv2.imread(image_path)
# 画像サイズを取得
h, w = img.shape[:2]

# 閾値の設定
threshold = 0.6

for pred in result["predictions"]:
    prob = pred["probability"]
    if prob < threshold:
        continue

    box = pred["boundingBox"]

    left = int(box["left"] * w)
    top = int(box["top"] * h)
    right = left + int(box["width"] * w)
    bottom = top + int(box["height"] * h)

    # 矩形を書く
    cv2.rectangle(img, (left, top), (right, bottom), (0, 0, 255), 2)

    # 確率表示
    cv2.putText(img, f"{pred['tagName']}{prob:2f}", (left, top - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

# 保存
cv2.imwrite("output.jpg", img)
print("保存しました")
