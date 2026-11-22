import os
# from kaggle.api.kaggle_api_extended import KaggleApi

def download_kaggle_dataset():
    data_dir = "./data"
    train_dir = os.path.join(data_dir, "training_set")
    test_dir = os.path.join(data_dir, "test_set")

    # Check to see dataset folders already exist and have files
    if os.path.exists(train_dir) and os.path.exists(test_dir) and \
       len(os.listdir(train_dir)) > 0 and len(os.listdir(test_dir)) > 0:
        print("Dataset exists locally. Skipping download from Kaggle.")
        return

    # print("Dataset not found locally. Downloading from Kaggle...")
    # os.makedirs(data_dir, exist_ok=True)

    # api = KaggleApi()
    # api.authenticate()

    # # Replace with target Kaggle dataset (e.g., 'username/dataset-name')
    # dataset_ref = "your-kaggle-username/your-dataset-name"
    # api.dataset_download_files(dataset_ref, path=data_dir, unzip=True)
    # print("Download and extraction complete.")