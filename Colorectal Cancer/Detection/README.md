# Colorectal Cancer Classification - Kaggle Notebook

This repository contains a Kaggle notebook designed to classify colorectal cancer (adenocarcinoma) versus normal tissue using histopathological images. The notebook leverages transfer learning with the ResNet50 model and is trained on a subset of the Lung and Colon Cancer Histopathological Images dataset from Kaggle.

## Dataset Used
- **Name**: Lung and Colon Cancer Histopathological Images
- **Source**: [Kaggle - Lung and Colon Cancer Dataset](https://www.kaggle.com/datasets/andrewmvd/lung-and-colon-cancer-histopathological-images)
- **Description**: This dataset contains histopathological images for lung and colon cancer diagnosis. For this notebook, only the colon image sets (`colon_image_sets`) are utilized, which include two classes:
  - `colon_aca`: Images of colorectal adenocarcinoma (cancerous tissue).
  - `colon_n`: Images of normal colorectal tissue.
- **Size**: Approximately 1.89 GB (as per the Data Explorer version 1).
- **Structure**: The dataset is organized into directories:
  - `lung_colon_image_set/colon_image_sets/colon_aca/`
  - `lung_colon_image_set/colon_image_sets/colon_n/`
  - Other directories (e.g., `lung_image_sets`) are ignored in this notebook.
- **Image Format**: JPEG images, originally 768x768 pixels, resized to 224x224 for model training.

## Notebook Properties
- **Purpose**: Binary classification of colorectal histopathological images (Cancer vs. Normal).
- **Model**: Transfer learning with ResNet50 (pre-trained on ImageNet), fine-tuned with custom layers.
- **Framework**: TensorFlow/Keras.
- **Input Size**: Images resized to 224x224x3 (RGB).
- **Batch Size**: 32.
- **Epochs**: Up to 20 (with early stopping after 5 epochs of no improvement on validation loss).
- **Optimizer**: Adam (learning rate = 0.001).
- **Loss Function**: Binary cross-entropy.
- **Metrics**: Accuracy.
- **Output**: Saves the trained model as `colon_cancer_model.h5` in the `/kaggle/working/` directory.
- **Runtime**: Approximately 10-20 minutes with GPU enabled on Kaggle.
- **Dependencies**: TensorFlow, Keras, NumPy, Matplotlib, Seaborn, Scikit-learn.

## How to Use the Notebook
1. **Access the Notebook**:
   - Go to [Kaggle](https://www.kaggle.com/) and log in or sign up.
   - Navigate to the "Notebooks" section or search for this notebook if uploaded.

2. **Set Up the Environment**:
   - Ensure the dataset "Lung and Colon Cancer Histopathological Images" is added to your Kaggle environment:
     - Go to the dataset page, click "Copy and Edit," or add it via the "Add Data" button in the notebook editor.
     - The dataset will be available at `/kaggle/input/lung-and-colon-cancer-histopathological-images/`.
   - Enable GPU acceleration in the notebook settings for faster training (optional but recommended).

3. **Run the Notebook**:
   - Copy the provided code into a new Kaggle notebook.
   - Execute each cell sequentially:
     - Cell 1: Imports libraries.
     - Cell 2: Loads and prepares the dataset.
     - Cell 3: Applies data preprocessing (caching, shuffling, prefetching).
     - Cell 4: Builds the ResNet50 model.
     - Cell 5: Trains the model with early stopping.
     - Cell 6: Evaluates the model and displays results (accuracy, classification report, confusion matrix).
     - Cell 7: Saves the model.
   - Monitor the output for training progress and evaluation metrics.

4. **Download the Model**:
   - After running Cell 7, the model will be saved as `colon_cancer_model.h5` in the `/kaggle/working/` directory.
   - Click the "Output" tab on the right side of the Kaggle interface.
   - Download the `colon_cancer_model.h5` file by clicking the download icon next to it.
   - Save it locally for use with the Streamlit app or other applications.

## Additional Instructions
- **Dependencies**: The notebook runs on Kaggle's default environment, which includes TensorFlow, Keras, etc. No additional installation is required within Kaggle.
- **Customization**: 
  - To fine-tune the model further, unfreeze the base model layers (`base_model.trainable = True`) after initial training and retrain.
  - Adjust hyperparameters (e.g., learning rate, epochs) in Cell 4 and Cell 5 as needed.
- **Troubleshooting**:
  - If the dataset is not found, ensure it’s correctly added to the input data section.
  - If runtime exceeds limits, reduce the number of epochs or batch size.

## Output Files
- **`colon_cancer_model.h5`**: The trained ResNet50 model file, saved in `/kaggle/working/`. This can be downloaded and used for inference in other applications (e.g., Streamlit app).

## License
- The code in this notebook is provided under the MIT License. The dataset usage is subject to Kaggle's terms and conditions.

## Acknowledgments
- Dataset provided by Andrew MVD on Kaggle.
- Built using TensorFlow/Keras and inspired by transfer learning best practices.

## Contact
For questions or contributions, please reach out via the Kaggle notebook comments or open an issue if this is hosted on a GitHub repository.

---
*Last updated: 08:26 PM IST, Sunday, October 19, 2025*