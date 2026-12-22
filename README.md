1. Установка:
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt

2. Скачивание даннх:
python scripts/download_data.py --dataset all --data-dir data

3. Обучение словаря:
python -m src.train_vocab --train-dir data/coco128/images/train2017 --output artifacts/kmeans.pkl --n-clusters 512 --max-descriptors 200000

4. Построение индекса:
python -m src.build_index --images-dir data/VOCdevkit/VOC2012/JPEGImages --kmeans artifacts/kmeans.pkl --output artifacts/index.csv --limit 1500

5. Запуск:
streamlit run app.py