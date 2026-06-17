from dotenv import load_dotenv 
import os 
load_dotenv() 
token = os.getenv("HUGGING_FACE_TOKEN") 
print(token) 
