import pandas as pd
from gliner import GLiNER
import streamlit as st
import time

def response_generator(r):
    response = r
    for word in response.split(" "):
        yield word + " "
        time.sleep(0.05)

data = pd.read_csv('cleaned_dataset.csv')

model = GLiNER.from_pretrained("urchade/gliner_medium-v2.1")

labels = ['food', 'ingredient']

st.title("Recipe Recommender with GLiNER Medium 2.1")

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

if prompt := st.chat_input("What ingredients do you want?"):
    st.chat_message("user").markdown(prompt)
    st.session_state.messages.append({"role": "user", "content": prompt})

    pred = model.predict_entities(prompt, labels)

    ingredients = []

    for i in range(len(pred)):
        temp = pred[i]['text'].split(' and ')

        for j in temp:
            ingredients.append(j)

    recipes = []

    for i in range(len(data)):
        dt = data.at[i, 'title']
        di = data.at[i, 'ingredients']
        dd = data.at[i, 'directions']
        dl = data.at[i, 'link']

        if all( ( (ing in di) | (ing in dd) ) for ing in ingredients):
            recipes.append( [dt, di, dd, dl] )

        if len(recipes) == 5:
            break

    result = ""

    if len(recipes) == 0:
        result = "Hmm... no matches :("
    else:
        result = "Oki doki!! Here's some matches:"

        for i in range(len(recipes)):
            result = result + "\n\n" + recipes[i][0] + " (" + recipes[i][3] + ")\n\nIngredients:\n" + recipes[i][1] + "\n\nDirections:\n" + recipes[i][2] + "\n\n\n"

    with st.chat_message("assistant"):
        response_stream = st.write_stream(response_generator(result))

    st.session_state.messages.append({"role": "assistant", "content": response_stream})


