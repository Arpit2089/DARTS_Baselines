import os
import urllib.request
import zipfile

def download_tiny_imagenet():
    # 1. Create the base 'dataset' directory
    base_dir = os.path.join(os.getcwd(), 'dataset')
    os.makedirs(base_dir, exist_ok=True)
    
    url = "http://cs231n.stanford.edu/tiny-imagenet-200.zip"
    zip_path = os.path.join(base_dir, "tiny-imagenet-200.zip")
    
    # The zip naturally extracts to a folder named "tiny-imagenet-200"
    extracted_default_dir = os.path.join(base_dir, "tiny-imagenet-200")
    # The target folder you requested
    target_dir = os.path.join(base_dir, "imagenet")

    if not os.path.exists(target_dir):
        # 2. Download the file
        if not os.path.exists(zip_path):
            print("Downloading Tiny-ImageNet (237 MB). This might take a minute...")
            urllib.request.urlretrieve(url, zip_path)
            print("Download complete!")

        # 3. Extract the file
        print("Extracting files...")
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(base_dir)
        
        # 4. Rename to match your requested folder structure
        print(f"Renaming extracted folder to '{target_dir}'...")
        os.rename(extracted_default_dir, target_dir)
        print("Extraction and setup complete!")
    else:
        print(f"Dataset already exists at {target_dir}. Ready to go!")

    # 5. Clean up the zip file
    if os.path.exists(zip_path):
        os.remove(zip_path)
        print("Cleaned up zip file.")

if __name__ == "__main__":
    download_tiny_imagenet()