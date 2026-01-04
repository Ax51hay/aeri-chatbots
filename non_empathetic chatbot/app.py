from flask import Flask, render_template, request, session, make_response
import warnings

chat_ended = False
profanity_level = 0
app = Flask(__name__)
warnings.filterwarnings("ignore", category=RuntimeWarning)
app.secret_key = 'secret-key'
from better_profanity import profanity

# Web route, handles session flow
@app.route("/", methods=["GET", "POST"])
def chat():
    global chat_ended, profanity_level

    #New conversation, resets everything and starts mode in morning
    if request.method == "GET":
        session.clear()
        session["history"] = []
        session["step"] = "0"
        name = request.cookies.get("name", "")
        mode = request.cookies.get("mode", "morning")
        session["mode"] = mode
        chat_ended = False
        profanity_level = 0

        #If the user previously provides a name, no need to enter it again as it is stored in a cookie
        if name:
            session["name"] = name
            if mode ==  "morning":
                #No use of the user's name, it is given just as a 'check it off the list'
                bot_msg = "Good morning. How are you feeling today?"
                session["step"] = "m1"
            else:
                bot_msg = "Good evening. How are you feeling now?"
                session["step"] = "e1"
        else:
            session["name"] = ""
            # More direct reminder for users before starting experiment, only shown once in each chatbot
            bot_msg = "Before our conversation, make sure that you have completed your Pre-Interaction Survey"
            session["history"].append(("bot", bot_msg))
            bot_msg = "I am EmoBot, your emotional support chatbot - what would you like me to call you?"

        #Adds message to history log, so user can see entire conversation
        session["history"].append(("bot", bot_msg))


    if request.method == "POST":
        #Receives user input
        name_input = request.form.get("name", "").strip()
        message_input = request.form.get("message", "").strip()

        profanity.load_censor_words()
        if message_input:
            if profanity.contains_profanity(message_input):
                if profanity_level == 1:
                    session["history"].append(("user", message_input))
                    if session["mode"] == "morning":
                        #Immediate termination of conversation upon multiple explicit language attempts
                        #Extremely blunt final message, shows annoyance with user
                        bot_msg = "That's it. Your morning check-in has concluded. Come back this evening."
                    else:
                        bot_msg = "That's it. Your evening check-in has concluded. Come back tomorrow morning."
                    session["history"].append(("bot", bot_msg))
                    chat_ended = True
                    #Toggles Mode
                    session["mode"] = "night" if session["mode"] == "morning" else "morning"
                    #Saves contextual information as cookies
                    response = make_response(render_template("index.html", history=session["history"], step=session["step"], name=session["name"], mode=session["mode"], chat_ended=chat_ended))
                    response.set_cookie("name", session["name"], max_age=60*60*24*7)
                    response.set_cookie("mode", session["mode"], max_age=60*60*24*7)
                    return response
                
                session["history"].append(("user", message_input))
                #Harsh message reacting to explicit inputs, shows signs of distress
                bot_msg = "I will not tolerate that sort of language in our conversation, if you use it again I will have no choice but to end it."
                session["history"].append(("bot", bot_msg))
                profanity_level += 1
                return render_template("index.html", history=session["history"], step=session["step"], name=session["name"], mode=session["mode"], chat_ended=chat_ended)

        if session["step"] == "0" and name_input:
            session["name"] = name_input
            bot_msg = f"How are you feeling today?"
            session["history"].append(("user", name_input))
            session["history"].append(("bot", bot_msg))
            session["step"] = "m1"

            response = make_response(render_template(
                "index.html",
                history=session["history"],
                step=session["step"],
                name=session["name"]
            ))
            response.set_cookie("name", name_input, max_age=60*60*24*7)  # 7 days
            response.set_cookie("mode", session["mode"], max_age=60*60*24*7)
            return response

        #MORNING SESSION
        elif session["step"] == "m1" and message_input:
            session["history"].append(("user", message_input))
            #No reactivity to what the user says, even if it doesn't make sense
            #Does not try to understand the user's messages
            bot_msg = "And what has made you feel this way?"
            session["history"].append(("bot", bot_msg))
            session["step"] = "m2"

        elif session["step"] == "m2" and message_input:
            session["history"].append(("user", message_input))
            #Blunt, monotonous tone
            bot_msg = "Right, have you got anything planned today?"
            session["history"].append(("bot", bot_msg))
            session["step"] = "m3"

        elif session["step"] == "m3" and message_input:
            session["history"].append(("user", message_input))
            bot_msg = "Ok, got it"
            session["history"].append(("bot", bot_msg))
            bot_msg = "Your morning check-in has concluded. Please come back this evening."
            session["history"].append(("bot", bot_msg))
            session["step"] = "m4"
            chat_ended = True

            #Toggles Mode
            session["mode"] = "night" if session["mode"] == "morning" else "morning"

            response = make_response(render_template(
                "index.html",
                history=session["history"],
                step=session["step"],
                name=session["name"],
                chat_ended=chat_ended
            ))
            response.set_cookie("name", session["name"], max_age=60*60*24*7)
            response.set_cookie("mode", session["mode"], max_age=60*60*24*7)
            return response
        
        #EVENING SESSION
        elif session["step"] == "e1" and message_input:
            session["history"].append(("user", message_input))
            #Doesn't adapt if the user previously states whether they had plans or not
            bot_msg = "Right, and what have you done today?"
            session["history"].append(("bot", bot_msg))
            session["step"] = "e2"

        elif session["step"] == "e2" and message_input:
            session["history"].append(("user", message_input))
            bot_msg = "Ok, got it."
            session["history"].append(("bot", bot_msg))
            bot_msg = "Your evening check-in has concluded. Please come back tomorrow morning."
            session["history"].append(("bot", bot_msg))
            session["step"] = "e3"
            chat_ended = True
            #Toggles Mode
            session["mode"] = "night" if session["mode"] == "morning" else "morning"

            response = make_response(render_template(
                "index.html",
                history=session["history"],
                step=session["step"],
                name=session["name"],
                chat_ended=chat_ended
            ))

            response.set_cookie("name", session["name"], max_age=60*60*24*7)
            response.set_cookie("mode", session["mode"], max_age=60*60*24*7)
            return response
        
    return render_template("index.html", history=session["history"], step=session["step"], name=session["name"], mode=session["mode"], chat_ended=chat_ended)

if __name__ == "__main__":
    import os
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)
