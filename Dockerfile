# Use official Python image
FROM python:3.10-slim

# Set working directory
WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y build-essential

# Copy dependencies
COPY requirements.txt .

# Install Python dependencies
RUN pip install --upgrade pip && pip install -r requirements.txt

# Copy your app files into the image
COPY . .

# Expose the Gradio default port
EXPOSE 7860

# Command to run the Gradio app
CMD ["python", "app.py"]
