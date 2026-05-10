from flask import Flask, request, jsonify, send_from_directory, render_template
from werkzeug.utils import secure_filename
import os
import logging
import numpy as np
import h5py
import timm
import torch
from torchvision import transforms
from PIL import Image

app = Flask(__name__, static_folder='static')

logging.basicConfig(level=logging.DEBUG, format='%(asctime)s - %(levelname)s - %(message)s')

# Load ResNetRS50 model using timm
logging.info("Loading ResNetRS50 model...")
model = timm.create_model('resnetrs50', pretrained=True)
model.eval()  # Set model to evaluation mode
logging.info("Model loaded successfully.")

# Load features from the HDF5 file
def load_features(hdf5_file_path):
    features_dict = {}
    with h5py.File(hdf5_file_path, 'r') as h5_file:
        for key in h5_file.keys():
            features_dict[key] = h5_file[key][:]
    return features_dict

# Set the path to your HDF5 file
HDF5_FILE_PATH = 'D:\\PROJECT\\Website\\features.h5'  # Update with your HDF5 file path

# Load features once at the start
features_dict = load_features(HDF5_FILE_PATH)

# Define paths for uploads and dataset images
UPLOAD_FOLDER = os.path.join(app.root_path, 'uploads')
DATASET_FOLDER = os.path.join(app.root_path, 'images')

# Ensure the UPLOAD_FOLDER and DATASET_FOLDER exist
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(DATASET_FOLDER, exist_ok=True)

# Set the upload folder for Flask app
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# Preprocessing function for ResNetRS50
preprocess = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

# Function to extract features from an image
def extract_features(img_path):
    logging.info(f"Extracting features from image: {img_path}")
    img = Image.open(img_path).convert('RGB')
    img_tensor = preprocess(img).unsqueeze(0)  # Add batch dimension
    with torch.no_grad():
        features = model(img_tensor)
    logging.debug(f"Extracted features: {features.flatten()[:5]}...")
    return features.flatten().numpy()

# Function to compare two images using cosine similarity
def compare_images_vgg(img1_path, img2_path):
    logging.info(f"Comparing images: {img1_path} and {img2_path}")
    try:
        img1_features = extract_features(img1_path)
        img2_features = extract_features(img2_path)
        
        logging.debug(f"Image 1 features: {img1_features[:5]}...")
        logging.debug(f"Image 2 features: {img2_features[:5]}...")
        
        similarity = np.dot(img1_features, img2_features) / (np.linalg.norm(img1_features) * np.linalg.norm(img2_features))
        similarity_percentage = int(similarity * 100)
        logging.info(f"Similarity between images: {similarity_percentage}%")
        
        return similarity_percentage
    except Exception as e:
        logging.error(f"Error during image comparison: {str(e)}")
        raise  # Re-raise the exception to be caught by the main process

# Function to compare an uploaded image to a dataset
def compare_image_to_dataset(image_path, features_dict, threshold=0.7):
    logging.info(f"Comparing image {image_path} to dataset.")
    try:
        img_features = extract_features(image_path)
        if img_features is None:
            logging.warning("No features extracted from image.")
            return None
        
        max_similarity = 0.0
        most_similar_image = None
        
        for img_name, features in features_dict.items():
            similarity = np.dot(img_features, features) / (np.linalg.norm(img_features) * np.linalg.norm(features))
            logging.debug(f"Comparing with {img_name}: similarity = {similarity}")
            if similarity >= threshold and similarity > max_similarity:
                max_similarity = similarity
                most_similar_image = (img_name, similarity)
        
        if most_similar_image is not None:
            logging.info(f"Most similar image found: {most_similar_image[0]} with similarity {most_similar_image[1]}")
            return [(most_similar_image[0], float(most_similar_image[1]))]
        else:
            logging.info("No similar picture found in the dataset.")
            return [("No similar picture found in the dataset", 0.0)]
    except Exception as e:
        logging.error(f"Error during dataset comparison: {str(e)}")
        raise  # Re-raise the exception to be caught by the main process

@app.route('/uploads/<filename>')
def serve_upload(filename):
    logging.info(f"Serving uploaded file: {filename}")
    return send_from_directory(app.config['UPLOAD_FOLDER'], filename)

@app.route('/static/<path:filename>')
def serve_static(filename):
    logging.info(f"Serving static file: {filename}")
    return send_from_directory(app.static_folder, filename)

@app.route('/process_images', methods=['POST'])
def process_images():
    try:
        logging.info("Processing uploaded images...")
        if 'file1' not in request.files or 'file2' not in request.files:
            return jsonify({'error': 'Both image files must be uploaded'}), 400

        file1 = request.files['file1']
        file2 = request.files['file2']

        if file1.filename == '' or file2.filename == '':
            return jsonify({'error': 'No selected files'}), 400

        file1_path = os.path.join(app.config['UPLOAD_FOLDER'], secure_filename(file1.filename))
        file2_path = os.path.join(app.config['UPLOAD_FOLDER'], secure_filename(file2.filename))
        
        file1.save(file1_path)
        file2.save(file2_path)
        logging.info("Images saved successfully.")

        # Compare images
        vgg_score = compare_images_vgg(file1_path, file2_path)
        
        return jsonify({
            'vgg_score': vgg_score,
            'uploaded_image1': '/uploads/' + secure_filename(file1.filename),
            'uploaded_image2': '/uploads/' + secure_filename(file2.filename),
        })
   
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/compare_image', methods=['POST'])
def compare_image():
    try:
        logging.info("Comparing uploaded image to dataset...")
        if 'file' not in request.files:
            return jsonify({'error': 'No file uploaded'}), 400
        
        file = request.files['file']
        if file.filename == '':
            return jsonify({'error': 'No selected file'}), 400

        file_path = os.path.join(app.config['UPLOAD_FOLDER'], secure_filename(file.filename))
        file.save(file_path)
        logging.info("File saved successfully.")

        # Compare the uploaded image with the dataset
        similarities = compare_image_to_dataset(file_path, features_dict)
        return jsonify({'similarities': similarities}), 200
    
    except Exception as e:
        app.logger.error(f'Error occurred: {str(e)}')
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    app.run(host='127.0.0.1', port=5500, debug=True)
