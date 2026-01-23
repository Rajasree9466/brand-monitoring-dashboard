import os

print("🚀 Starting Zomato Brand Monitoring System...\n")

os.system("python preprocessing/text_cleaner.py")
os.system("python models/sentiment_model.py")
os.system("python alerts/alert_system.py")

print("\n✅ Pipeline completed successfully")
print("👉 Run dashboard using:")
print("streamlit run dashboards/dashboard.py")
