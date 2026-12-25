# Use a lightweight Python image
FROM python:3.12-slim

# Set working directory inside container
WORKDIR /app

# Install system dependencies (OpenMP for XGBoost)
RUN apt-get update && apt-get install -y libgomp1 && rm -rf /var/lib/apt/lists/*

# Copy requirements and install
COPY requirements*.txt ./
RUN pip install --no-cache-dir -r requirements.txt

# Copy the rest of the application
COPY app app
COPY src src
COPY models models
COPY .streamlit .streamlit

# Expose the port Streamlit runs on
EXPOSE 8501

# Command to run the app
CMD ["streamlit", "run", "app/dashboard.py", "--server.port=8501", "--server.address=0.0.0.0"]