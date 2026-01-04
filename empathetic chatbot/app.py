from flask import Flask, render_template, request, session, make_response
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer
from scipy.spatial.distance import cosine
from nltk.stem.snowball import PorterStemmer
import numpy as np
import re
import warnings
import string
import random
from better_profanity import profanity


app = Flask(__name__)
warnings.filterwarnings("ignore", category=RuntimeWarning)
app.secret_key = 'secret-key'
mood = None
reason = ""
chat_ended = False
profanity_check = False
mood_error = 0

# Mood datasets
moods = {
    "happy": [
        "I am feeling good today", "I am well thank you", "I'm good",
        "I'm feeling happy", "I'm so happy", "I'm so excited", "Today I am feeling happy",
        "I'm feeling joyful", "Things are going really well", "I'm feeling optimistic today",
        "I'm in a great mood!", "Life is good right now", "I'm quite cheerful",
        "I feel content and peaceful", "I'm full of energy today", "I'm feeling positive",
        "Everything feels right today", "Not too bad", "I'm over the moon",
        "I'm feeling better now", "I'm better", "Couldn't be happier",
        "Everything's going my way", "Feeling fantastic!", "I'm in high spirits",
        "I feel on top of the world", "I can't stop smiling", "It's been such a good day",
        "Everything feels light and easy", "I'm feeling amazing", "I'm pumped up",
        "Feeling great about life", "I'm totally chilled and happy", "I feel lucky today",
        "Everything feels perfect", "This day is just awesome", "I'm so grateful right now",
        "I'm beaming with joy", "I feel alive", "Everything's just clicking today",
        "I'm relaxed and content", "I'm super hyped", "I'm ecstatic", "Feeling cheerful",
        "Things couldn't be better", "Life feels beautiful", "I'm feeling blessed",
        "I'm great thanks for asking", "I'm doing well", "I'm fine thank you", "I'm really happy", "I'm ok thanks",
        "I'm happier now","I'm feeling really good today, thanks!", "I'm doing amazing"
    ],

    "sad": [
        "I'm feeling down", "Today hasn't been great", "I'm not doing so well",
        "I'm a bit sad", "I feel really low today", "I've been feeling blue", "I'm upset",
        "I'm having a hard day", "I just feel empty", "Things have been rough",
        "I feel like crying", "I'm emotionally drained", "I feel hopeless",
        "I'm feeling a little lost", "My mood is really low", "I'm feeling lonely",
        "I'm not in the best headspace right now", "I'm feeling quite sad today",
        "I am feeling terrible", "I am devastated", "I'm not the best", "I'm feeling bad",
        "I feel broken inside", "I can't seem to cheer up", "I'm down in the dumps",
        "It's just not my day", "I feel so flat", "I'm heartbroken", "I'm really low",
        "I feel crushed", "I'm drowning in my thoughts", "I feel empty inside",
        "I feel invisible", "It's been tough lately", "I don't feel like myself",
        "I feel so small right now", "I'm feeling numb", "Everything feels heavy",
        "I feel worn out emotionally", "I feel defeated", "I feel like giving up",
        "I'm struggling to cope", "I feel overwhelmed", "Everything feels grey",
        "I just want to be alone", "I feel drained", "I feel worthless",
        "I wish I felt better", "I'm not very happy", "I'm feeling miserable",
        "Not so good", "I'm feeling worse", "I'm feeling sadder", "Not too good",
        "I'm so sad", "I feel terrible"
    ],

    "angry": [
        "I'm really annoyed", "I'm frustrated today", "Things are making me angry",
        "I'm feeling irritated", "I'm mad right now", "I'm seriously pissed off",
        "I can't deal with this!", "Everything is getting on my nerves", "I'm so fed up",
        "I'm losing my patience", "People keep pushing my buttons", "I'm just in a bad mood",
        "I'm raging inside", "I feel so tense and angry", "This day has been infuriating",
        "I'm seething right now", "My temper is running thin", "I've had enough",
        "I'm fuming", "I feel furious", "I'm boiling with anger", "I'm completely riled up",
        "This is beyond frustrating", "I'm livid", "I'm so mad I could scream",
        "I'm on edge today", "Everything is irritating me", "I'm short-tempered right now",
        "I can't keep my cool", "I'm so wound up", "I feel aggressive",
        "I'm snapping at everything", "I'm ready to explode", "I'm burning with anger",
        "I'm not in the mood for this", "I feel bitter", "I'm in a foul mood",
        "This is driving me crazy", "I'm so annoyed right now", "I'm worked up",
        "I can't stand this anymore", "Everything feels infuriating", "I'm about to blow up",
        "I'm so over this", "I'm seriously irritated", "This has ticked me off",
        "I'm mad as hell", "My patience is gone", "I'm heated up", "I'm angrier",
        "I'm in a terrible mood", "I'm so angry right now", "I am angry", "I am very angry"
    ]
}


# Preprocess input via tokenisation and stemming
def preprocess(user_input):
    p_stemmer = PorterStemmer()
    tokens = re.findall(r'\b\w+\b', user_input.lower())
    stemmed_tokens = [p_stemmer.stem(token) for token in tokens]
    return " ".join(stemmed_tokens)

# Prepare training data
processed_moods = {intent: [preprocess(p) for p in phrases] for intent, phrases in moods.items()}
#Merges all moods together
all_phrases = [phrase for phrases in processed_moods.values() for phrase in phrases]
count_vectorizer = CountVectorizer()
tfidf_transformer = TfidfTransformer()
#Creates count matrix
count_matrix = count_vectorizer.fit_transform(all_phrases)
#Converts into TF-IDF matrix
tfidf_matrix = tfidf_transformer.fit_transform(count_matrix)
tfidf_vectors = tfidf_matrix.toarray()

# Match user mood
def mood_matching(user_input):
    input_vector = tfidf_transformer.transform(count_vectorizer.transform([preprocess(user_input)])).toarray()[0]
    #Caluclates cosine similarity inversely
    similarities = [1 - cosine(input_vector, vec) for vec in tfidf_vectors]

    #NaN checking and threshold confimations
    if np.isnan(max(similarities)) or max(similarities) < 0.7:
        return None
    #Finds phrase that best matches input
    best_match_index = np.argmax(similarities)

    intent_lengths = [len(phrases) for phrases in processed_moods.values()]
    cumulative_lengths = np.cumsum(intent_lengths)
    for i, length in enumerate(cumulative_lengths):
        if best_match_index < length:
            return list(processed_moods.keys())[i]

#Changes the pronouns given in user input so it can be referred to in the chatbots responses
def process_input(reason):
    reason = reason.strip().rstrip(string.punctuation)
    tokens = reason.lower().split()
    converted_tokens = []
    for token in tokens:
        if token == "i" or token == "we":
            converted_tokens.append("you")
        elif token == "my" or token == "our":
            converted_tokens.append("your")
        elif token == "i've":
            converted_tokens.append("you've")
        elif token == "i'm":
            converted_tokens.append("you're")
        elif token == "am":
            converted_tokens.append("are")
        elif token == "you":
            converted_tokens.append("me")
        elif token == "your":
            converted_tokens.append("my")
        elif token == "i'll":
            converted_tokens.append("you'll")
        else:
            converted_tokens.append(token)
    return " ".join(converted_tokens)

#Handles the return of a profanity acknowledgement message, only will send it once
def profanity_note(user_input):
    global profanity_check
    profanity.load_censor_words()
    if profanity.contains_profanity(user_input) and not profanity_check:
        bot_msg = f"Explicit language can be a great way to let out emotions, {session['name'].capitalize()} - just make sure you're not offending anyone when you're using it!"
        session["history"].append(("bot", bot_msg))
        profanity_check = True

# Web route, handles session flow and processes user inputs
@app.route("/", methods=["GET", "POST"])
def chat():
    global mood, reason, chat_ended, profanity_check, mood_error

    #New conversation, resets everything and starts mode in morning
    if request.method == "GET":
        session.clear()
        session["history"] = []
        session["step"] = "0"
        name = request.cookies.get("name", "")
        mode = request.cookies.get("mode", "morning")
        last_emotion = request.cookies.get("last_emotion", "")
        plans = request.cookies.get("plans", "no")
        session["plans"] = plans
        session["last_emotion"] = last_emotion
        session["mode"] = mode
        chat_ended = False
        profanity_check = False
        mood_error = 0

        #Upon the start of a morning, the last day's contexts are removed
        #If the user previously provides a name, no need to enter it again as it is stored in a cookie
        if name:
            session["name"] = name
            if mode ==  "morning":
                session["last_emotion"] = ""
                bot_msg = f"Good morning, {name.capitalize()}! How are you feeling today?"
                session["step"] = "m1"
            else:
                #Refers to earlier expressed mood and tailors accordingly
                if session["last_emotion"] == "happy":
                    bot_msg = f"Good evening, {name.capitalize()}! I hope your day has continued to be as good as it started! How are you feeling now?"
                elif session["last_emotion"] == "sad":
                    bot_msg = f"Good evening, {name.capitalize()}! I hope your day has improved since the last time I spoke to you, how are you feeling now?"
                elif session["last_emotion"] == "angry":
                    bot_msg = f"Good evening, {name.capitalize()}! Hopefully you have had some time to decompress since our last check-in. How are you doing now?"
                else:
                    #Fallback measure
                    bot_msg = f"Good evening, {name.capitalize()}! How are you feeling?"
                session["step"] = "e1"
        else:
            session["name"] = ""
            #Polite reminder for users before starting experiment, only shown once in each chatbot
            bot_msg = "Before we start our conversation, please make sure that you have completed the Pre-Interaction Survey!"
            session["history"].append(("bot", bot_msg))
            bot_msg = "Hi! I am EmoBot, your emotional support chatbot - what would you like me to call you?"

        #Adds message to history log, so user can see entire conversation
        session["history"].append(("bot", bot_msg))


    if request.method == "POST":
        #Receives user input
        name_input = request.form.get("name", "").strip()
        message_input = request.form.get("message", "").strip()

        if session["step"] == "0" and name_input:
            session["name"] = name_input
            #Will consistently refer to the user by name
            bot_msg = f"Nice to meet you {name_input.capitalize()}, how are you feeling today?"
            session["history"].append(("user", name_input))
            session["history"].append(("bot", bot_msg))
            session["step"] = "m1"

            #Saves contextual information as cookies
            response = make_response(render_template(
                "index.html",
                history=session["history"],
                step=session["step"],
                name=session["name"]
            ))
            response.set_cookie("name", name_input, max_age=60*60*24*7)  # 7 days timespan for cookie
            response.set_cookie("mode", session["mode"], max_age=60*60*24*7)
            response.set_cookie("last_emotion", session["last_emotion"], max_age=60*60*24*7)
            response.set_cookie("plans", session["plans"], max_age=60*60*24*7)
            return response


        #MORNING SESSION
        elif session["step"] == "m1" and message_input:
            session["history"].append(("user", message_input))
            #Used in all session steps to immediately check for profnaity before processing inputs
            profanity_note(message_input)
            mood = mood_matching(message_input)
            if mood != None:

                session["last_emotion"] = mood
                #Saves expressed emotion as a cookie so it can be referenced in the evening
                response = make_response(render_template(
                    "index.html",
                    history=session["history"],
                    step=session["step"],
                    name=session["name"]
                ))
                response.set_cookie("last_emotion", mood, max_age=60*60*24*7)
                response.set_cookie("name", session["name"], max_age=60*60*24*7)
                response.set_cookie("mode", session["mode"], max_age=60*60*24*7)
                response.set_cookie("plans", session["plans"], max_age=60*60*24*7)

                #Tailors the language used by the chatbot depending on the mood expressed
                if mood == "happy":
                    #Response variability, in most cases there are 3 messages to choose from for each scenario
                    bot_msg = random.choice([
                        f"I'm so glad to hear you're feeling happy today, {session['name'].capitalize()}!",
                        f"That's wonderful to hear, {session['name'].capitalize()}!",
                        f"Great! Happiness looks good on you, {session['name'].capitalize()}!"
                    ])

                elif mood == "sad":
                    bot_msg = random.choice([
                        f"I'm sorry to hear you're feeling sad, {session['name'].capitalize()}. Maybe I can help.",
                        f"Ah so today's not been the best so far has it, {session['name'].capitalize()}? Let's talk about it.",
                        f"Oh no! Let's see what we can do to improve your mood today, {session['name'].capitalize()}."
                    ])

                elif mood == "angry":
                    bot_msg = random.choice([
                        f"It's okay to feel angry, {session['name'].capitalize()}. Let's talk about it."
                        f"I hear you, {session['name'].capitalize()}, and I'm here to listen.",
                        f"Anger is valid, {session['name'].capitalize()}. You're not alone."
                    ])
                
                session["history"].append(("bot", bot_msg))

                #Prompts the user to answer next question in a way that acknowledges their current mood
                if mood == "happy":
                    bot_msg = random.choice([
                        "Would you like to share what's brought on your good mood?",
                        "What's made today a happy one for you?",
                        "Tell me, what's been lifting your spirits today?"
                    ])
                elif mood == "sad":
                    bot_msg = random.choice([
                        "Sad days happen to all of us, would you like to share what has been on your mind lately?",
                        "Would talking about it help? What's been troubling you?",
                        "Do you want to tell me what's making you feel this way?"
                    ])
                elif mood == "angry":
                    bot_msg = random.choice([
                        "If you don't mind sharing, what's been triggering these feelings today?",
                        "Would you like to talk about what's made you feel this way?",
                        "I'm here to listen - what's causing these emotions today?"
                    ])

                session["history"].append(("bot", bot_msg))
                session["step"] = "m2"
                #Progresses to next state
            else:
                #Will reprompt the user, first implicitly, then explicitly after several failed matching attempts
                if mood_error >= 1:
                    bot_msg = f"Sorry {session['name'].capitalize()}, I still couldn't catch how you're feeling - would you say that you are happy, sad or angry?"
                else:
                    bot_msg = f"I'm not quite sure I got how you're feeling, would you be able to describe your emotions to me in a different/more direct way?"
                    mood_error += 1
                session["history"].append(("bot", bot_msg))

        elif session["step"] == "m2" and message_input:
            session["history"].append(("user", message_input))
            profanity_note(message_input)
            reason = message_input.lower()
            reason = process_input(reason)

            #Appropriate reactions to what the user is saying
            if mood == "happy":
                bot_msg = random.choice([
                    "Wow, that's amazing!",
                    "That sounds awesome!",
                    "No way, that sounds great!"
                ])

            elif mood == "sad":
                bot_msg = random.choice([
                    "Ah, I can imagine how that must make you feel",
                    "I can see how that might have dampened your mood",
                    f"Ah, it's understandable why this would be upsetting you."
                ])

            elif mood == "angry":
                bot_msg = random.choice([
                    "That sounds incredibly frustrating, I can see why it's caused your mood to worsen.",
                    "Wow, I can't imagine how angry you must be feeling.",
                    "Ah, I can completely understand how frustrated you must be feeling about this."
                ])

            session["history"].append(("bot", bot_msg))

            if mood == "happy":
                bot_msg = random.choice([
                    "It is important to maintain a happy mood for as long as you can, have you got any plans for the rest of today that will keep you in good spirits?",
                    "What's are you doing next to keep the positivity going?",
                    "Do you have anything fun planned that will keep your spirits high?"
                ])

            elif mood == "sad":
                bot_msg = random.choice([
                    "Why don't we try to brighten your mood? Have you got anything planned today that will lift your spirits?",
                    #Offers general advice on how to improve user's mood
                    "Doing something enjoyable can help improve your mood - do you have any plans?",
                    "Is there something that you're looking forward to doing today?"
                ])

            elif mood == "angry":
                bot_msg = random.choice([
                    "Maybe it would be good to take your mind off of things by doing something else, have you got anything planned for the rest of today?",
                    "A distraction could help - what are your plans later on today?",
                    "What are you planning to do for the rest of today? Sometimes a change of focus helps."
                ])

            session["history"].append(("bot", bot_msg))
            session["step"] = "m3"

        elif session["step"] == "m3" and message_input:
            session["history"].append(("user", message_input))
            profanity_note(message_input)

            #Actively checks if the user has plans or not, and frames its responses accordingly
            no_plans_keywords = ["nothing", "no", "not really", "none", "don't have", "do not have", "i don't", "nope", "nah", "i haven't"]
            has_no_plans = any(kw in message_input.lower() for kw in no_plans_keywords)

            if has_no_plans:
                session["plans"] = "no"
                #Will still reassure the user and comfort them if they don't have plans
                if mood == "happy":
                    bot_msg = random.choice([
                        f"That's totally fine! Sometimes having no plans is the best way to relax and enjoy your day, {session['name'].capitalize()}!",
                        f"Spontaneous days can be the most fun sometimes, {session['name'].capitalize()}!",
                        f"Sounds like a pretty chill day then! Make the most of your free time, {session['name'].capitalize()}!"
                    ])

                elif mood == "sad":
                    bot_msg = random.choice([
                        f"That's okay, {session['name'].capitalize()}. Even a quiet day can bring some peace. Try to do one small thing that brings you comfort.",
                        f"No plans can be a chance to rest. Maybe a gentle walk, a movie, or even just some music could help lift your mood.",
                        f"I get that. It's okay to not have anything lined up. Sometimes the best plan is just taking care of yourself."
                    ])

                elif mood == "angry":
                    bot_msg = random.choice([
                        f"Having no plans can be an opportunity to take a breather, {session['name'].capitalize()}. Maybe a little time for yourself will help cool things down.",
                        f"That might actually be for the best today. A free schedule gives you space to reflect or reset.",
                        f"Totally understandable. Try to do something calming - even a bit of downtime could help ease the tension."
                    ])
            else:
                session["plans"] = "yes"
                if mood == "happy":
                    bot_msg = random.choice([
                        f"Sounds great! That combined with how {reason} is sure to keep you in the perfect mood!",
                        f"Wow that sounds amazing! I think I'm getting FOMO just thinking about it!",
                        f"Awesome! Doing that and thinking about how {reason} will definitely keep your spirits high!!"
                    ])
                elif mood == "sad":
                    bot_msg = random.choice([
                        f"Sometimes when you're upset, talking through it with someone takes the burden off. If you feel comfortable disclosing how {reason}, maybe talk to someone you trust.",
                        f"Hopefully you'll feel a lot better after you've finished your plans, they do sound really fun!",
                        f"If you're still feeling down later on, opening up to someone close to you about how {reason} can really lighten the emotional load."
                    ])
                elif mood == "angry":
                    bot_msg = random.choice([
                        f"Everyone feels anger and frustration sometimes, but it shows that we care about something.",
                        f"That sounds really good, hopefully you can let off some steam later on.",
                        f"Channeling your feelings can help - it's okay to acknowledge the impact of {reason}, just try not to let it consume you."
                    ])

            session["history"].append(("bot", bot_msg))

            if mood == "happy":
                #Closing statement, lets user know to come back in evening
                bot_msg = random.choice([
                    f"Well I think that you have a great day ahead of you, {session['name'].capitalize()}. I can't wait to hear all about it this evening!",
                    f"Keep that joyful energy going today, {session['name'].capitalize()}! We'll catch up this evening!",
                    f"I'm really glad that today's going well for you so far {session['name'].capitalize()} - I'll look forward to hearing about it tonight!"
                ])

            elif mood == "sad":
                bot_msg = random.choice([
                    f"I really hope that your day improves, {session['name'].capitalize()}. Hopefully tonight's check-in will be better!",
                    f"Take care of yourself today, {session['name'].capitalize()}. We will chat this evening!",
                    f"I'll be here to listen to how the rest of the day pans out for you this evening, {session['name'].capitalize()}!"
                ])

            elif mood == "angry":
                bot_msg = random.choice([
                    f"I hope things start to feel better soon, {session['name'].capitalize()}. Let me now how it goes tonight!",
                    f"Try to take some time out for yourself today, {session['name'].capitalize()}. We'll chat some more this evening!",
                    f"I'll be here when you're ready to talk again later on, {session['name'].capitalize()}."
                ])

            session["history"].append(("bot", bot_msg))
            session["step"] = "m4"
            chat_ended = True

            #Toggles mode
            session["mode"] = "night" if session["mode"] == "morning" else "morning"

            #Saves up to date version of user's name, mode, last emotion and whether they have plans in cookies so they cna be used across sessions
            response = make_response(render_template(
                "index.html",
                history=session["history"],
                step=session["step"],
                name=session["name"],
                chat_ended=chat_ended
            ))
            response.set_cookie("name", session["name"], max_age=60*60*24*7)
            response.set_cookie("mode", session["mode"], max_age=60*60*24*7)
            response.set_cookie("last_emotion", session["last_emotion"], max_age=60*60*24*7)
            response.set_cookie("plans", session["plans"], max_age=60*60*24*7)
            return response
        
        #EVENING SESSION
        elif session["step"] == "e1" and message_input:
            session["history"].append(("user", message_input))
            profanity_note(message_input)
            mood = mood_matching(message_input)
            if mood != None:
                if mood == "happy":
                    #Will return a special message if morning and evening moods match and stay consistent
                    if session["last_emotion"] == mood:
                        bot_msg = f"Ah! So a happy day all around then, {session['name'].capitalize()}!"
                    elif session["last_emotion"] == "":
                        bot_msg = f"Ah! That's good to hear, {session['name'].capitalize()}!"
                    else:
                        bot_msg = random.choice([
                            #Shows that it remembers that the user was not feeling as good earlier
                            f"I'm so glad to hear you're feeling happier now, {session['name'].capitalize()}!",
                            f"That's wonderful to hear, {session['name'].capitalize()}!",
                            f"Oh {session['name'].capitalize()}, it's wonderful to hear that you are feeling much better than before!"
                        ])

                elif mood == "sad":
                    if session["last_emotion"] == mood:
                        bot_msg = f"Oh no. Sorry to hear that your day hasn't much improved, {session['name'].capitalize()}."
                    elif session["last_emotion"] == "happy":
                        bot_msg = f"Oh no! I'm sorry to hear that your day has worsened, {session['name'].capitalize()}."
                    else:
                        bot_msg = f"Ah so today didn't end up being the best did it, {session['name'].capitalize()}? Let's talk about it.",

                elif mood == "angry":
                    if session["last_emotion"] == mood:
                        bot_msg = f"Ah. Don't worry {session['name'].capitalize()}, sometimes it takes multiple days for frustrations to reside."
                    elif session["last_emotion"] == "happy":
                        bot_msg = f"Oh no! I'm sorry to hear that your day has worsened, {session['name'].capitalize()}."
                    else:
                        bot_msg = random.choice([
                        f"It's okay to feel angry, {session['name'].capitalize()}. Let's talk about it."
                        f"I hear you, {session['name'].capitalize()}, and I'm here to listen.",
                        ])
                
                session["history"].append(("bot", bot_msg))

                #Will refer to user's (lack of) plans in next question
                if session["plans"] == "yes":
                    bot_msg = random.choice([
                        "You mentioned that you had some plans today, did you end up doing them? How did they go?",
                        "Did you end up doing everything you said you would today?",
                        "I know you mentioned that you had some plans today, how did they go?",
                        "You said that you may have had some plans for today, did you manage to do them?"
                    ])

                else:
                    if mood == "happy":
                        bot_msg = random.choice([
                            "You also mentioned that you were free as a kite today, did you end up doing something spontaneous or have you just been chilling?",
                            "I remember you not having any plans for today, I bet it must have been nice to relax! What did you end up getting up to, if anything?",
                            "Was your day as chilled out as you originally planned?"
                        ])
                        
                    elif mood == "sad":
                        bot_msg = random.choice([
                            "Since you weren't planning on doing much today, did you manage to take it easy or was it a tough day?",
                            "You said you didn't have any plans today - did you find some time to unwind and decompress?",
                            "You mentioned having a quiet day ahead - how did that go? Sometimes doing nothing can help, right?"
                        ])

                    elif mood == "angry":
                        bot_msg = random.choice([
                            "You said you didn't have any plans today - have you had a chance to cool off?",
                            "Since you were free today, did you use the time to relax or did things feel too tense?",
                            "You planned to have a calm day, but sometimes that's easier said than done - how did your day turn out?"
                        ])

                session["history"].append(("bot", bot_msg))
                session["step"] = "e2"
            else:
                if mood_error >= 1:
                    #Error handling due to potential mood mismatches
                    bot_msg = f"Sorry {session['name'].capitalize()}, I still couldn't catch how you're feeling - would you say that you are happy, sad or angry?"
                else:
                    bot_msg = f"I'm not quite sure I got how you're feeling, would you be able to describe your emotions to me in a different/more direct way?"
                    mood_error += 1
                session["history"].append(("bot", bot_msg))

        elif session["step"] == "e2" and message_input:
            session["history"].append(("user", message_input))
            profanity_note(message_input)

            #Closing message, appropriate to user's current emotion
            if mood == "happy":
                bot_msg = random.choice([
                    f"Well I'm really glad that you have had a nice end to your day, {session['name'].capitalize()}! Enjoy the good vibes and have a restful night, I'll talk to you again in the morning!",
                    f"Well I hope you keep this positive energy as you relax for the evening, {session['name'].capitalize()}. We'll catch up tomorrow!",
                    f"Well I'm really glad that today went well for you {session['name'].capitalize()} - have a good night's sleep and we'll chat tomorrow morning!"
                ])

            elif mood == "sad":
                bot_msg = random.choice([
                    f"Well try to be kind to yourself tonight {session['name'].capitalize()}, and get some good rest. Hopefully by tomorrow's check-in you will feel much better!",
                    f"Well try to take some deep breaths and let go of today's worries, {session['name'].capitalize()}. Sleep well and we'll talk tomorrow.",
                    f"Well remember to give yourself space to heal and recharge, {session['name'].capitalize()}. I'll be looking forward to catching up with you tomorrow morning."
                ])

            elif mood == "angry":
                bot_msg = random.choice([
                    f"Well between now and when you sleep, take a moment to calm down and leave the stress behind you, {session['name'].capitalize()}. I'll check in with you tomorrow morning.",
                    f"Well try to focus on something peaceful as you wind down tonight, {session['name'].capitalize()}. Rest up, and I'll talk to you tomorrow.",
                    f"Well I hope you take it easy, {session['name'].capitalize()} - it's very important to release any tension before bed. Get some rest and we'll chat tomorrow morning."
                ])

            session["history"].append(("bot", bot_msg))
            session["history"].append(("bot", "Good night!"))
            session["step"] = "e3"
            chat_ended = True
            #Toggle Mode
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
            response.set_cookie("last_emotion", session["last_emotion"], max_age=60*60*24*7)
            response.set_cookie("plans", session["plans"], max_age=60*60*24*7)
            return response

    return render_template("index.html", history=session["history"], step=session["step"], name=session["name"], mode=session["mode"], chat_ended=chat_ended)

if __name__ == "__main__":
    import os
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)