
import streamlit as st
import numpy as np
import pickle
from tensorflow import keras

st.cache_data.clear()
st.session_state.clear()

# Load the saved model and scaler
model = keras.models.load_model('breast_cancer_model.h5')
scaler = pickle.load(open('scaler.pkl', 'rb'))

# Create the Streamlit app
st.title('Breast Cancer Classification App')

st.write('Enter the following measurements to predict if the tumor is Malignant (0) or Benign (1):')

# Get user input for the selected features
mean_radius = st.number_input('Mean Radius')
mean_texture = st.number_input('Mean Texture')
mean_perimeter = st.number_input('Mean Perimeter')
mean_area = st.number_input('Mean Area')

# Create a button to make predictions
if st.button('Predict'):
    # Create a numpy array with the input data (filling missing features with zeros)
    input_data = np.zeros(30) # Initialize with zeros for all 30 features
    # Assign the user-provided values to the correct indices
    # You'll need to know the original order of features when the scaler was fitted
    # Based on the original data, the first 4 features are the ones we selected
    input_data[0] = mean_radius
    input_data[1] = mean_texture
    input_data[2] = mean_perimeter
    input_data[3] = mean_area


    # Reshape the numpy array
    input_data_reshaped = input_data.reshape(1, -1)

    # Standardize the input data
    input_data_std = scaler.transform(input_data_reshaped)

    # Make prediction
    prediction = model.predict(input_data_std)
    prediction_label = np.argmax(prediction)

    # Display the result
    if prediction_label == 0:
        st.write('The tumor is Malignant')
    else:
        st.write('The tumor is Benign')