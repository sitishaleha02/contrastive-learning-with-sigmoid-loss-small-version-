import requests

url = "https://upload.wikimedia.org/wikipedia/commons/thumb/1/12/Tabby_cat_with_visible_nictitating_membrane.jpg/250px-Tabby_cat_with_visible_nictitating_membrane.jpg"  # example dog
img = requests.get(url).content

with open("example.jpg", "wb") as f:
    f.write(img)
