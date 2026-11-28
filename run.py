from app.core.config import get_settings
settings = get_settings()
print(f"App Name: {settings.app_name}")
print(f"App Environment: {settings.app_env}")   
print(f"Groq API Key: {settings.groq_api_key}")