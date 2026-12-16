"""Streamlit interface for scoring insurance policy offer prospects."""

from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import math
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
from sklearn.metrics import accuracy_score, average_precision_score, brier_score_loss, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score
from database import DB_PATH, campaign_outcome_summaries, import_source_dataset, list_campaigns, load_campaign, save_campaign, update_campaign_outcomes


ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "outputs" / "best_model.joblib"
METRICS_PATH = ROOT / "outputs" / "model_metrics.csv"
COMPARISON_IMAGE = ROOT / "outputs" / "model_comparison.png"
FEATURE_IMPORTANCE_PATH = ROOT / "outputs" / "feature_importance.csv"
REQUIRED_FEATURES = {
    "Gender", "Age", "Driving_License", "Region_Code", "Previously_Insured",
    "Vehicle_Age", "Vehicle_Damage", "Annual_Premium", "Policy_Sales_Channel", "Vintage",
}

TRANSLATIONS = {
    "hi": {
        "Language": "भाषा", "Campaign setup": "अभियान सेटअप", "PolicyPulse · Customer intelligence": "PolicyPulse · ग्राहक जानकारी",
        "Discover your next policy yes.": "अपने अगले संभावित ग्राहक को पहचानें।", "Score a customer list in one go, or enter one customer's details for a quick offer-response estimate.": "ग्राहकों की सूची स्कोर करें या किसी एक ग्राहक की जानकारी भरकर ऑफ़र स्वीकार करने की संभावना देखें।",
        "Customer list": "ग्राहक सूची", "Single customer": "एक ग्राहक", "Campaign history": "अभियान इतिहास", "Model overview": "मॉडल परिचय",
        "Response probability cutoff": "जवाब की संभावना की सीमा", "Raise the cutoff for a shorter, higher-confidence call list. Lower it to reach more potential buyers.": "सीमा बढ़ाने पर छोटी और अधिक स्कोर वाली कॉल सूची मिलेगी। सीमा घटाने पर अधिक संभावित ग्राहक शामिल होंगे।",
        "Team call capacity (customers)": "टीम कितने ग्राहकों को कॉल कर सकती है", "The app will suggest a score cutoff and shortlist for this many calls.": "ऐप इतनी कॉल के लिए स्कोर सीमा और प्राथमिकता सूची सुझाएगा।",
        "Upload customer CSV": "ग्राहकों की CSV अपलोड करें", "What should my file include?": "मेरी फ़ाइल में क्या होना चाहिए?", "id is optional. Existing Response values are ignored during scoring.": "id देना वैकल्पिक है। स्कोर करते समय मौजूदा Response मान अनदेखे होंगे।",
        "Your campaign starts here": "अपना अभियान यहाँ शुरू करें", "Make every outreach count": "हर संपर्क को उपयोगी बनाएं", "Upload a customer list and estimate each customer's likelihood of accepting a policy offer. Explore score patterns, choose an outreach cutoff, and export a prioritized list.": "ग्राहकों की सूची अपलोड करें और नीति ऑफ़र स्वीकार करने की संभावना देखें। स्कोर समझें, संपर्क सीमा चुनें और प्राथमिकता सूची डाउनलोड करें।",
        "Quick tip": "उपयोगी सुझाव", "Start with a small CSV to explore the scores. Then adjust the cutoff until the priority list fits your campaign capacity.": "स्कोर देखने के लिए छोटी CSV से शुरू करें। फिर सीमा बदलें ताकि प्राथमिकता सूची आपकी टीम की क्षमता में रहे।",
        "Three simple steps": "तीन आसान चरण", "Download sample customer CSV": "नमूना ग्राहक CSV डाउनलोड करें", "Preview the expected file format": "फ़ाइल का नमूना प्रारूप देखें", "How your data becomes a prediction": "आपके डेटा से अनुमान कैसे बनता है",
        "Customer data": "ग्राहक डेटा", "Prepare features": "विशेषताएँ तैयार करें", "Trained model": "प्रशिक्षित मॉडल", "Offer response score": "ऑफ़र जवाब स्कोर", "Prioritized call list": "प्राथमिकता कॉल सूची",
        "Call-list helper": "कॉल सूची सुझाव", "Apply capacity-based cutoff": "क्षमता के अनुसार सीमा लागू करें", "Campaign snapshot": "अभियान सारांश", "Where are your prospects?": "संभावित ग्राहक स्कोर में कहाँ हैं?", "Prospect mix": "संभावित ग्राहकों का विभाजन", "Customers": "ग्राहक", "Probability band": "संभावना स्तर",
        "Ready for your team": "आपकी टीम के लिए तैयार", "Your priority call list": "प्राथमिकता कॉल सूची", "Why did this customer get this score?": "इस ग्राहक को यह स्कोर क्यों मिला?", "Choose a scored customer": "स्कोर किया ग्राहक चुनें", "Save campaign to database": "अभियान डेटाबेस में सेव करें", "Download scored CSV": "स्कोर की गई CSV डाउनलोड करें", "Download capacity shortlist": "क्षमता के अनुसार सूची डाउनलोड करें",
        "Quick customer check": "एक ग्राहक का त्वरित अनुमान", "Enter one customer's details": "एक ग्राहक की जानकारी भरें", "Fill in the customer and vehicle information to estimate whether they may accept the insurance offer.": "ग्राहक और वाहन की जानकारी भरें, ताकि बीमा ऑफ़र स्वीकार करने की संभावना का अनुमान मिले।",
        "Gender": "लिंग", "Female": "महिला", "Male": "पुरुष", "Age": "आयु", "Has a valid driving license": "वैध ड्राइविंग लाइसेंस है", "Region code": "क्षेत्र कोड", "Previously insured": "पहले से बीमित", "Vehicle age": "वाहन की आयु", "Vehicle had damage before": "वाहन को पहले नुकसान हुआ है", "Annual premium": "वार्षिक प्रीमियम", "Policy sales channel": "पॉलिसी बिक्री माध्यम", "Customer relationship (days)": "ग्राहक संबंध (दिन)", "Yes": "हाँ", "No": "नहीं", "Predict offer response": "ऑफ़र का जवाब अनुमानित करें", "Estimated chance of accepting the offer": "ऑफ़र स्वीकार करने की अनुमानित संभावना", "Why this score?": "यह स्कोर क्यों?",
        "Saved campaigns": "सेव किए अभियान", "No campaigns saved yet. Score a customer file, then select ‘Save campaign to database’ to build your history.": "अभी कोई अभियान सेव नहीं है। ग्राहक फ़ाइल स्कोर करके ‘अभियान डेटाबेस में सेव करें’ चुनें।", "Import actual campaign outcomes": "अभियान के वास्तविक परिणाम जोड़ें", "Download outcome CSV template": "परिणाम CSV टेम्पलेट डाउनलोड करें", "Outcome CSV": "परिणाम CSV", "Match outcomes to this campaign": "परिणामों को इस अभियान से मिलाएं", "Results against actual outcomes": "वास्तविक परिणामों के साथ तुलना", "Saved priority list": "सेव की गई प्राथमिकता सूची",
        "How the predictor performs": "मॉडल का प्रदर्शन", "Which features carry the most signal?": "कौन-सी विशेषताएँ अधिक प्रभाव डालती हैं?", "Model performance comparison": "मॉडल प्रदर्शन तुलना", "Top customer features · permutation importance": "ग्राहक की प्रमुख विशेषताएँ · permutation महत्त्व", "Ask about app features. This built-in help assistant does not send messages to an external chatbot.": "ऐप के बारे में पूछें। यह सहायता चैट किसी बाहरी सेवा को संदेश नहीं भेजती।", "Hello! Ask me about CSV scoring, single-customer predictions, call capacity, score explanations, campaign history, or the model overview.": "नमस्ते! CSV स्कोर, एक ग्राहक का अनुमान, कॉल क्षमता, स्कोर का कारण, अभियान इतिहास या मॉडल के बारे में पूछें।",
        "Ask about CSV, single customer, cutoff, history…": "CSV, एक ग्राहक, सीमा या इतिहास के बारे में पूछें…", "PolicyPulse Assistant": "PolicyPulse सहायता", "Recorded revenue": "दर्ज आय",
    },
    "mr": {
        "Language": "भाषा", "Campaign setup": "मोहीम सेटअप", "PolicyPulse · Customer intelligence": "PolicyPulse · ग्राहक माहिती",
        "Discover your next policy yes.": "तुमचा पुढील संभाव्य ग्राहक शोधा.", "Score a customer list in one go, or enter one customer's details for a quick offer-response estimate.": "ग्राहकांची यादी स्कोअर करा किंवा एका ग्राहकाची माहिती भरून ऑफर स्वीकारण्याची शक्यता तपासा.",
        "Customer list": "ग्राहक यादी", "Single customer": "एक ग्राहक", "Campaign history": "मोहीम इतिहास", "Model overview": "मॉडेल आढावा",
        "Response probability cutoff": "प्रतिसाद शक्यता मर्यादा", "Raise the cutoff for a shorter, higher-confidence call list. Lower it to reach more potential buyers.": "मर्यादा वाढवल्यास कमी आणि अधिक स्कोअर असलेली कॉल यादी मिळेल. मर्यादा कमी केल्यास अधिक संभाव्य ग्राहक समाविष्ट होतील.",
        "Team call capacity (customers)": "टीमची कॉल क्षमता (ग्राहक)", "The app will suggest a score cutoff and shortlist for this many calls.": "या कॉल संख्येसाठी अॅप स्कोअर मर्यादा आणि प्राधान्य यादी सुचवेल.",
        "Upload customer CSV": "ग्राहक CSV अपलोड करा", "What should my file include?": "माझ्या फाइलमध्ये काय असावे?", "id is optional. Existing Response values are ignored during scoring.": "id ऐच्छिक आहे. स्कोअर करताना सध्याची Response मूल्ये दुर्लक्षित केली जातील.",
        "Your campaign starts here": "तुमची मोहीम इथून सुरू करा", "Make every outreach count": "प्रत्येक संपर्क परिणामकारक करा", "Upload a customer list and estimate each customer's likelihood of accepting a policy offer. Explore score patterns, choose an outreach cutoff, and export a prioritized list.": "ग्राहक यादी अपलोड करून पॉलिसी ऑफर स्वीकारण्याची शक्यता तपासा. स्कोअरचे नमुने पाहा, संपर्क मर्यादा निवडा आणि प्राधान्य यादी डाउनलोड करा.",
        "Quick tip": "उपयुक्त सूचना", "Start with a small CSV to explore the scores. Then adjust the cutoff until the priority list fits your campaign capacity.": "स्कोअर पाहण्यासाठी छोटी CSV वापरा. नंतर टीमच्या क्षमतेनुसार मर्यादा ठरवा.",
        "Three simple steps": "तीन सोप्या पायऱ्या", "Download sample customer CSV": "नमुना ग्राहक CSV डाउनलोड करा", "Preview the expected file format": "अपेक्षित फाइल स्वरूप पाहा", "How your data becomes a prediction": "तुमच्या डेटावरून अंदाज कसा तयार होतो",
        "Customer data": "ग्राहक डेटा", "Prepare features": "वैशिष्ट्ये तयार करा", "Trained model": "प्रशिक्षित मॉडेल", "Offer response score": "ऑफर प्रतिसाद स्कोअर", "Prioritized call list": "प्राधान्य कॉल यादी",
        "Call-list helper": "कॉल यादी सहाय्यक", "Apply capacity-based cutoff": "क्षमतेनुसार मर्यादा लागू करा", "Campaign snapshot": "मोहीम सारांश", "Where are your prospects?": "संभाव्य ग्राहकांचे स्कोअर कसे आहेत?", "Prospect mix": "संभाव्य ग्राहकांचे विभाजन", "Customers": "ग्राहक", "Probability band": "शक्यता स्तर",
        "Ready for your team": "तुमच्या टीमसाठी तयार", "Your priority call list": "प्राधान्य कॉल यादी", "Why did this customer get this score?": "या ग्राहकाला हा स्कोअर का मिळाला?", "Choose a scored customer": "स्कोअर केलेला ग्राहक निवडा", "Save campaign to database": "मोहीम डेटाबेसमध्ये जतन करा", "Download scored CSV": "स्कोअर केलेली CSV डाउनलोड करा", "Download capacity shortlist": "क्षमतेनुसार यादी डाउनलोड करा",
        "Quick customer check": "एका ग्राहकाचा झटपट अंदाज", "Enter one customer's details": "एका ग्राहकाची माहिती भरा", "Fill in the customer and vehicle information to estimate whether they may accept the insurance offer.": "ग्राहक आणि वाहनाची माहिती भरून विमा ऑफर स्वीकारण्याची शक्यता तपासा.",
        "Gender": "लिंग", "Female": "महिला", "Male": "पुरुष", "Age": "वय", "Has a valid driving license": "वैध वाहनचालक परवाना आहे", "Region code": "प्रदेश कोड", "Previously insured": "यापूर्वी विमा होता", "Vehicle age": "वाहनाचे वय", "Vehicle had damage before": "वाहनाचे यापूर्वी नुकसान झाले आहे", "Annual premium": "वार्षिक विमा हप्ता", "Policy sales channel": "पॉलिसी विक्री माध्यम", "Customer relationship (days)": "ग्राहक संबंध (दिवस)", "Yes": "होय", "No": "नाही", "Predict offer response": "ऑफर प्रतिसादाचा अंदाज", "Estimated chance of accepting the offer": "ऑफर स्वीकारण्याची अंदाजित शक्यता", "Why this score?": "हा स्कोअर का?",
        "Saved campaigns": "जतन केलेल्या मोहिमा", "No campaigns saved yet. Score a customer file, then select ‘Save campaign to database’ to build your history.": "अद्याप मोहीम जतन केलेली नाही. ग्राहक फाइल स्कोअर करून ‘मोहीम डेटाबेसमध्ये जतन करा’ निवडा.", "Import actual campaign outcomes": "मोहिमेचे प्रत्यक्ष परिणाम जोडा", "Download outcome CSV template": "परिणाम CSV नमुना डाउनलोड करा", "Outcome CSV": "परिणाम CSV", "Match outcomes to this campaign": "परिणाम या मोहिमेशी जुळवा", "Results against actual outcomes": "प्रत्यक्ष परिणामांशी तुलना", "Saved priority list": "जतन केलेली प्राधान्य यादी",
        "How the predictor performs": "मॉडेलची कामगिरी", "Which features carry the most signal?": "कोणती वैशिष्ट्ये अधिक प्रभाव टाकतात?", "Model performance comparison": "मॉडेल कामगिरी तुलना", "Top customer features · permutation importance": "प्रमुख ग्राहक वैशिष्ट्ये · permutation महत्त्व", "Ask about app features. This built-in help assistant does not send messages to an external chatbot.": "अॅपबद्दल विचारा. ही मदत सुविधा संदेश बाहेरील सेवेकडे पाठवत नाही.", "Hello! Ask me about CSV scoring, single-customer predictions, call capacity, score explanations, campaign history, or the model overview.": "नमस्कार! CSV स्कोअरिंग, एका ग्राहकाचा अंदाज, कॉल क्षमता, स्कोअरचे स्पष्टीकरण, मोहीम इतिहास किंवा मॉडेलबद्दल विचारा.",
        "Ask about CSV, single customer, cutoff, history…": "CSV, एक ग्राहक, मर्यादा किंवा इतिहासाबद्दल विचारा…", "PolicyPulse Assistant": "PolicyPulse सहाय्य", "Recorded revenue": "नोंदवलेले उत्पन्न",
    },
}

TRANSLATIONS["hi"].update({
    "The trained model was not found. Run `python train_model.py` from the project folder first.": "प्रशिक्षित मॉडल नहीं मिला। पहले प्रोजेक्ट फ़ोल्डर से `python train_model.py` चलाएं।",
    "Raise the cutoff for a shorter, higher-confidence call list. Lower it to reach more potential buyers.": "सीमा बढ़ाने पर छोटी और अधिक स्कोर वाली कॉल सूची मिलेगी। सीमा घटाने पर अधिक संभावित ग्राहक शामिल होंगे।",
    "For a team capacity of": "टीम की क्षमता",
    "the top-scored shortlist cutoff is": "हो तो शीर्ष स्कोर वाली सूची की सीमा",
    "Customers scored": "स्कोर किए ग्राहक", "Prioritize for outreach": "संपर्क के लिए प्राथमिकता", "Share above cutoff": "सीमा से ऊपर का हिस्सा", "Estimated offer accepts": "अनुमानित ऑफ़र स्वीकृतियां",
    "Estimated chance of accepting the offer": "ऑफ़र स्वीकार करने की अनुमानित संभावना", "Predicted likelihood of response": "जवाब की अनुमानित संभावना", "Your cutoff": "आपकी सीमा",
    "Customer score": "ग्राहक स्कोर", "Probability": "संभावना", "Decrease in ROC-AUC when feature is shuffled": "फ़ीचर बदलने पर ROC-AUC में कमी", "Score": "स्कोर", "Accuracy": "सटीकता", "Precision": "प्रिसिजन", "Recall": "रिकॉल", "F1": "F1", "Roc Auc": "ROC-AUC", "Pr Auc": "PR-AUC",
    "Matched customers": "मिलान किए ग्राहक", "Actual response rate": "वास्तविक जवाब दर", "Accuracy": "सटीकता", "Precision": "प्रिसिजन", "Recall": "रिकॉल", "F1 score": "F1 स्कोर", "Top 10% response rate": "शीर्ष 10% जवाब दर", "Top 10% lift over baseline": "आधार दर से शीर्ष 10% वृद्धि",
    "Feature": "विशेषता", "Customer value": "ग्राहक का मान", "Compared with": "तुलना का मान", "Score change": "स्कोर में बदलाव", "Direction": "दिशा", "Raises score": "स्कोर बढ़ाता है", "Lowers score": "स्कोर घटाता है", "No change": "कोई बदलाव नहीं",
    "Likely to accept": "स्वीकार करने की संभावना अधिक", "Less likely to accept": "स्वीकार करने की संभावना कम", "Could not read this CSV:": "यह CSV पढ़ी नहीं जा सकी:", "Missing required columns:": "ज़रूरी कॉलम नहीं मिले:", "The uploaded CSV has no customer rows.": "अपलोड की गई CSV में ग्राहक की पंक्तियां नहीं हैं।",
    "Use a controlled campaign test before changing channel budgets. The predictions rank likelihood; they do not establish causal effects.": "चैनल बजट बदलने से पहले नियंत्रित अभियान परीक्षण करें। अनुमान संभावना के अनुसार क्रम देते हैं; वे कारण-प्रभाव सिद्ध नहीं करते।",
})
TRANSLATIONS["mr"].update({
    "The trained model was not found. Run `python train_model.py` from the project folder first.": "प्रशिक्षित मॉडेल सापडले नाही. आधी प्रकल्प फोल्डरमधून `python train_model.py` चालवा.",
    "For a team capacity of": "टीमची क्षमता",
    "the top-scored shortlist cutoff is": "असल्यास सर्वोच्च स्कोअर यादीची मर्यादा",
    "Customers scored": "स्कोअर केलेले ग्राहक", "Prioritize for outreach": "संपर्कासाठी प्राधान्य", "Share above cutoff": "मर्यादेपेक्षा जास्त प्रमाण", "Estimated offer accepts": "अंदाजित ऑफर स्वीकृती",
    "Estimated chance of accepting the offer": "ऑफर स्वीकारण्याची अंदाजित शक्यता", "Predicted likelihood of response": "अंदाजित प्रतिसाद शक्यता", "Your cutoff": "तुमची मर्यादा",
    "Customer score": "ग्राहक स्कोअर", "Probability": "शक्यता", "Decrease in ROC-AUC when feature is shuffled": "वैशिष्ट्य बदलल्यावर ROC-AUC मधील घट", "Score": "स्कोअर", "Accuracy": "अचूकता", "Precision": "प्रिसिजन", "Recall": "रिकॉल", "F1": "F1", "Roc Auc": "ROC-AUC", "Pr Auc": "PR-AUC",
    "Matched customers": "जुळलेले ग्राहक", "Actual response rate": "प्रत्यक्ष प्रतिसाद दर", "F1 score": "F1 स्कोअर", "Top 10% response rate": "शीर्ष 10% प्रतिसाद दर", "Top 10% lift over baseline": "मूळ दराच्या तुलनेत शीर्ष 10% वाढ",
    "Feature": "वैशिष्ट्य", "Customer value": "ग्राहकाचे मूल्य", "Compared with": "तुलना मूल्य", "Score change": "स्कोअरमधील बदल", "Direction": "दिशा", "Raises score": "स्कोअर वाढवते", "Lowers score": "स्कोअर कमी करते", "No change": "बदल नाही",
    "Likely to accept": "स्वीकारण्याची शक्यता जास्त", "Less likely to accept": "स्वीकारण्याची शक्यता कमी", "The uploaded CSV has no customer rows.": "अपलोड केलेल्या CSV मध्ये ग्राहकांच्या नोंदी नाहीत.",
    "Use a controlled campaign test before changing channel budgets. The predictions rank likelihood; they do not establish causal effects.": "चॅनेल बजेट बदलण्यापूर्वी नियंत्रित मोहीम चाचणी करा. अंदाज शक्यतेनुसार क्रम लावतात; ते कारण-परिणाम सिद्ध करत नाहीत.",
})

TRANSLATIONS["hi"].update({
    "Campaign name": "अभियान का नाम", "Upload": "अपलोड करें", "Explore": "देखें", "Activate": "शुरू करें", "Add a customer CSV in the sidebar.": "साइडबार में ग्राहक CSV जोड़ें।", "Tune the cutoff and inspect the score patterns.": "सीमा बदलें और स्कोर देखें।", "Download the ranked list for your campaign.": "अभियान के लिए क्रमबद्ध सूची डाउनलोड करें।",
    "Could not read this CSV:": "यह CSV पढ़ी नहीं जा सकी:", "Missing required columns:": "ज़रूरी कॉलम नहीं मिले:", "Could not score these records. Check that the column values match the expected format. Details:": "इन रिकॉर्ड का स्कोर नहीं बन सका। कॉलम मानों का प्रारूप जांचें। विवरण:",
    "Sum of customer response probabilities. This is an estimate, not a count of confirmed acceptances.": "ग्राहक जवाब संभावनाओं का कुल। यह अनुमान है, पुष्टि की गई स्वीकृतियों की संख्या नहीं।", "For a team capacity of": "टीम की क्षमता", "the top-scored shortlist cutoff is": "हो तो शीर्ष स्कोर सूची की सीमा", "Apply capacity-based cutoff": "क्षमता के अनुसार सीमा लगाएं", "Set the sidebar cutoff to the score of the last customer in your capacity-sized shortlist.": "साइडबार की सीमा को आपकी क्षमता सूची के आखिरी ग्राहक के स्कोर पर सेट करें।",
    "Customers scored": "स्कोर किए ग्राहक", "Prioritize for outreach": "संपर्क प्राथमिकता", "Share above cutoff": "सीमा से ऊपर का हिस्सा", "Estimated offer accepts": "अनुमानित ऑफ़र स्वीकृतियां", "Predicted likelihood of response": "जवाब की अनुमानित संभावना", "Your cutoff": "आपकी सीमा", "Customers": "ग्राहक", "Probability band": "संभावना स्तर",
    "Campaign saved to the local database": "अभियान स्थानीय डेटाबेस में सेव हुआ", "Open Campaign history to review it.": "इसे देखने के लिए अभियान इतिहास खोलें।", "Could not save this campaign:": "यह अभियान सेव नहीं हो सका:", "This is a model estimate based on historical offer responses, not a guarantee of what the customer will choose.": "यह पुराने ऑफ़र जवाबों पर आधारित मॉडल अनुमान है, ग्राहक के निर्णय की गारंटी नहीं।", "Each comparison changes one feature to a typical source-data value and keeps the others fixed. This shows model sensitivity, not cause and effect.": "हर तुलना में एक विशेषता को स्रोत डेटा के सामान्य मान से बदला जाता है और बाकी स्थिर रहते हैं। यह मॉडल की संवेदनशीलता दिखाता है, कारण-प्रभाव नहीं।", "No feature comparisons were available for this profile.": "इस प्रोफ़ाइल के लिए विशेषता तुलना उपलब्ध नहीं है।",
    "Likely to accept": "स्वीकार करने की संभावना अधिक", "Less likely to accept": "स्वीकार करने की संभावना कम", "Estimated offer acceptance is above your current": "ऑफ़र स्वीकार करने का अनुमान आपकी मौजूदा सीमा से ऊपर है", "Estimated offer acceptance is below your current": "ऑफ़र स्वीकार करने का अनुमान आपकी मौजूदा सीमा से नीचे है", "cutoff.": "की सीमा।", "Could not score this customer. Check the entered values. Details:": "इस ग्राहक का स्कोर नहीं बन सका। दर्ज मान जांचें। विवरण:",
    "Source customers and scored campaign runs are stored locally in": "स्रोत ग्राहक और स्कोर किए अभियान स्थानीय रूप से यहां सेव हैं:", "Imported original customer records from the project CSV into the database.": "मूल ग्राहक रिकॉर्ड प्रोजेक्ट CSV से डेटाबेस में जोड़े गए।", "Score a customer file, then select ‘Save campaign to database’ to build your history.": "ग्राहक फ़ाइल स्कोर करें, फिर इतिहास बनाने के लिए ‘अभियान डेटाबेस में सेव करें’ चुनें।", "Explore a saved campaign": "सेव किया अभियान देखें", "Import actual campaign outcomes": "वास्तविक अभियान परिणाम जोड़ें", "Upload a CSV with customer id and actual Response (0 = no, 1 = yes). An optional Revenue column records realized revenue for each customer.": "ग्राहक id और वास्तविक Response (0 = नहीं, 1 = हाँ) वाली CSV अपलोड करें। Revenue कॉलम वैकल्पिक है।", "Download outcome CSV template": "परिणाम CSV नमूना डाउनलोड करें", "Outcome CSV": "परिणाम CSV", "Match outcomes to this campaign": "परिणाम इस अभियान से मिलाएं", "No customer IDs matched this campaign. Check that the outcome file IDs match the uploaded customer list.": "इस अभियान से कोई ग्राहक ID नहीं मिला। परिणाम फ़ाइल की ID अपलोड की गई सूची से मिलाएं।", "Matched outcomes for customers; outcome rows did not match.": "ग्राहकों के परिणाम मिले; कुछ परिणाम पंक्तियों का मिलान नहीं हुआ।", "Could not read the outcome file:": "परिणाम फ़ाइल पढ़ी नहीं जा सकी:", "Results against actual outcomes": "वास्तविक परिणामों से तुलना", "Matched customers": "मिलान किए ग्राहक", "Actual response rate": "वास्तविक जवाब दर", "Accuracy": "सटीकता", "Precision": "प्रिसिजन", "Recall": "रिकॉल", "F1 score": "F1 स्कोर", "Top 10% response rate": "शीर्ष 10% जवाब दर", "Top 10% lift over baseline": "आधार दर से शीर्ष 10% वृद्धि", "Recorded revenue": "दर्ज आय", "Actual response rate by score decile": "स्कोर समूह के अनुसार वास्तविक जवाब दर", "Saved priority list": "सेव प्राथमिकता सूची", "Download saved campaign CSV": "सेव अभियान CSV डाउनलोड करें",
    "How the predictor performs": "मॉडल का प्रदर्शन", "The selected model is the Random Forest saved from the comparison of Logistic Regression, Decision Tree, and Random Forest. Evaluation below uses a held-out test set; it is not a guarantee of future campaign performance.": "चुना गया मॉडल Random Forest है। नीचे के माप अलग रखे परीक्षण डेटा पर हैं; वे भविष्य के अभियान की गारंटी नहीं हैं।", "Model performance comparison": "मॉडल प्रदर्शन तुलना", "Score": "स्कोर", "Which features carry the most signal?": "कौन-सी विशेषताएँ अधिक प्रभाव डालती हैं?", "Top customer features · permutation importance": "प्रमुख ग्राहक विशेषताएँ · permutation महत्त्व", "Use a controlled campaign test before changing channel budgets. The predictions rank likelihood; they do not establish causal effects.": "चैनल बजट बदलने से पहले नियंत्रित अभियान परीक्षण करें। अनुमान संभावना क्रम देते हैं; कारण-प्रभाव सिद्ध नहीं करते।", "ROC-AUC comparison · held-out test": "ROC-AUC तुलना · अलग रखा परीक्षण डेटा", "Call capacity": "कॉल क्षमता", "Precision and recall trade-off": "Precision और recall का संतुलन",
})
TRANSLATIONS["mr"].update({
    "Campaign name": "मोहीमेचे नाव", "Upload": "अपलोड करा", "Explore": "पाहा", "Activate": "सुरू करा", "Add a customer CSV in the sidebar.": "साइडबारमध्ये ग्राहक CSV जोडा.", "Tune the cutoff and inspect the score patterns.": "मर्यादा बदला आणि स्कोअरचे नमुने पाहा.", "Download the ranked list for your campaign.": "मोहिमेसाठी क्रमवारी लावलेली यादी डाउनलोड करा.",
    "Could not read this CSV:": "ही CSV वाचता आली नाही:", "Missing required columns:": "आवश्यक स्तंभ गहाळ आहेत:", "Could not score these records. Check that the column values match the expected format. Details:": "या नोंदींचा स्कोअर करता आला नाही. स्तंभातील मूल्यांचे स्वरूप तपासा. तपशील:",
    "Sum of customer response probabilities. This is an estimate, not a count of confirmed acceptances.": "ग्राहक प्रतिसाद शक्यतांची बेरीज. हा अंदाज आहे, निश्चित स्वीकृतींची संख्या नाही.", "For a team capacity of": "टीमची क्षमता", "the top-scored shortlist cutoff is": "असल्यास सर्वोच्च स्कोअर यादीची मर्यादा", "Apply capacity-based cutoff": "क्षमतेनुसार मर्यादा लागू करा", "Set the sidebar cutoff to the score of the last customer in your capacity-sized shortlist.": "साइडबार मर्यादा क्षमतेच्या यादीतील शेवटच्या ग्राहकाच्या स्कोअरवर सेट करा.",
    "Customers scored": "स्कोअर केलेले ग्राहक", "Prioritize for outreach": "संपर्कासाठी प्राधान्य", "Share above cutoff": "मर्यादेपेक्षा जास्त प्रमाण", "Estimated offer accepts": "अंदाजित ऑफर स्वीकृती", "Predicted likelihood of response": "अंदाजित प्रतिसाद शक्यता", "Your cutoff": "तुमची मर्यादा", "Customers": "ग्राहक", "Probability band": "शक्यता स्तर",
    "Campaign saved to the local database": "मोहीम स्थानिक डेटाबेसमध्ये जतन केली", "Open Campaign history to review it.": "पाहण्यासाठी मोहीम इतिहास उघडा.", "Could not save this campaign:": "ही मोहीम जतन करता आली नाही:", "This is a model estimate based on historical offer responses, not a guarantee of what the customer will choose.": "हा मागील ऑफर प्रतिसादांवर आधारित मॉडेलचा अंदाज आहे; ग्राहक काय निवडेल याची हमी नाही.", "Each comparison changes one feature to a typical source-data value and keeps the others fixed. This shows model sensitivity, not cause and effect.": "प्रत्येक तुलनेत एक वैशिष्ट्य स्रोत डेटाच्या सामान्य मूल्याने बदलले जाते आणि बाकी स्थिर ठेवले जाते. यामुळे मॉडेलची संवेदनशीलता दिसते, कारण-परिणाम नाही.", "No feature comparisons were available for this profile.": "या प्रोफाइलसाठी वैशिष्ट्य तुलना उपलब्ध नाही.",
    "Likely to accept": "स्वीकारण्याची शक्यता जास्त", "Less likely to accept": "स्वीकारण्याची शक्यता कमी", "Estimated offer acceptance is above your current": "ऑफर स्वीकारण्याचा अंदाज सध्याच्या मर्यादेपेक्षा जास्त आहे", "Estimated offer acceptance is below your current": "ऑफर स्वीकारण्याचा अंदाज सध्याच्या मर्यादेपेक्षा कमी आहे", "cutoff.": "मर्यादा.", "Could not score this customer. Check the entered values. Details:": "या ग्राहकाचा स्कोअर करता आला नाही. भरलेली मूल्ये तपासा. तपशील:",
    "Source customers and scored campaign runs are stored locally in": "स्रोत ग्राहक आणि स्कोअर केलेल्या मोहिमा येथे स्थानिकरित्या जतन होतात:", "Imported original customer records from the project CSV into the database.": "मूळ ग्राहक नोंदी प्रकल्प CSV मधून डेटाबेसमध्ये आयात केल्या.", "Score a customer file, then select ‘Save campaign to database’ to build your history.": "ग्राहक फाइल स्कोअर करून ‘मोहीम डेटाबेसमध्ये जतन करा’ निवडा.", "Explore a saved campaign": "जतन केलेली मोहीम पाहा", "Import actual campaign outcomes": "मोहिमेचे प्रत्यक्ष परिणाम जोडा", "Download outcome CSV template": "परिणाम CSV नमुना डाउनलोड करा", "Outcome CSV": "परिणाम CSV", "Match outcomes to this campaign": "परिणाम या मोहिमेशी जुळवा", "Results against actual outcomes": "प्रत्यक्ष परिणामांशी तुलना", "Matched customers": "जुळलेले ग्राहक", "Actual response rate": "प्रत्यक्ष प्रतिसाद दर", "Accuracy": "अचूकता", "Precision": "प्रिसिजन", "Recall": "रिकॉल", "F1 score": "F1 स्कोअर", "Top 10% response rate": "शीर्ष 10% प्रतिसाद दर", "Top 10% lift over baseline": "मूळ दराच्या तुलनेत शीर्ष 10% वाढ", "Recorded revenue": "नोंदवलेले उत्पन्न", "Saved priority list": "जतन केलेली प्राधान्य यादी", "Download saved campaign CSV": "जतन केलेली मोहीम CSV डाउनलोड करा",
    "How the predictor performs": "मॉडेलची कामगिरी", "Model performance comparison": "मॉडेल कामगिरी तुलना", "Score": "स्कोअर", "Which features carry the most signal?": "कोणती वैशिष्ट्ये अधिक प्रभाव टाकतात?", "Top customer features · permutation importance": "प्रमुख ग्राहक वैशिष्ट्ये · permutation महत्त्व", "Use a controlled campaign test before changing channel budgets. The predictions rank likelihood; they do not establish causal effects.": "चॅनेल बजेट बदलण्यापूर्वी नियंत्रित मोहीम चाचणी करा. अंदाज शक्यतेनुसार क्रम लावतात; कारण-परिणाम सिद्ध करत नाहीत.", "ROC-AUC comparison · held-out test": "ROC-AUC तुलना · राखीव चाचणी डेटा", "Call capacity": "कॉल क्षमता", "Precision and recall trade-off": "Precision आणि recall मधील तडजोड",
})
TRANSLATIONS["hi"].update({
    "Fill in actual offer results for this campaign's customer IDs. Response: 1 = accepted, 0 = did not accept. Revenue is optional and must be non-negative.": "इस अभियान के ग्राहक IDs के सामने वास्तविक परिणाम भरें। Response: 1 = स्वीकार किया, 0 = स्वीकार नहीं किया। Revenue वैकल्पिक है और शून्य से कम नहीं हो सकता।",
    "This campaign has no customer IDs, so actual outcomes cannot be matched safely. Include a unique `id` column when scoring the customer CSV.": "इस अभियान में ग्राहक IDs नहीं हैं, इसलिए वास्तविक परिणामों का सुरक्षित मिलान संभव नहीं है। ग्राहक CSV स्कोर करते समय अलग-अलग मान वाला `id` कॉलम शामिल करें।",
    "Response must contain only 0 or 1 values, or be blank for a customer without an outcome yet.": "Response में केवल 0 या 1 रखें; जिन ग्राहकों का परिणाम अभी नहीं है उनके लिए इसे खाली छोड़ें।",
    "Customer ID": "ग्राहक ID", "Matched customers": "मिलान किए ग्राहक", "Actual response rate": "वास्तविक जवाब दर", "Accuracy": "सटीकता", "Precision": "प्रिसिजन", "Recall": "रिकॉल", "F1 score": "F1 स्कोर", "Brier score · lower is better": "Brier स्कोर · कम बेहतर", "ROC-AUC": "ROC-AUC",
    "Predicted vs actual response by score band": "स्कोर समूह के अनुसार अनुमानित और वास्तविक जवाब", "Actual response rate": "वास्तविक जवाब दर", "Mean predicted probability": "औसत अनुमानित संभावना", "Score band (1 = lowest, 10 = highest)": "स्कोर समूह (1 = सबसे कम, 10 = सबसे अधिक)", "Response rate": "जवाब दर", "Confusion matrix at the campaign cutoff": "अभियान सीमा पर confusion matrix", "Model prediction": "मॉडल का अनुमान", "Actual outcome": "वास्तविक परिणाम",
    "These metrics describe customers with imported outcomes. If outcomes are available only for contacted customers, the measured performance may not represent the full customer list.": "ये माप उन्हीं ग्राहकों के हैं जिनके परिणाम आयात किए गए हैं। यदि परिणाम केवल संपर्क किए गए ग्राहकों के लिए हैं, तो यह प्रदर्शन पूरी ग्राहक सूची का प्रतिनिधित्व नहीं कर सकता।",
})
TRANSLATIONS["mr"].update({
    "Fill in actual offer results for this campaign's customer IDs. Response: 1 = accepted, 0 = did not accept. Revenue is optional and must be non-negative.": "या मोहिमेतील ग्राहक IDs समोर प्रत्यक्ष परिणाम भरा. Response: 1 = स्वीकारले, 0 = स्वीकारले नाही. Revenue ऐच्छिक आहे आणि शून्यापेक्षा कमी नसावे.",
    "This campaign has no customer IDs, so actual outcomes cannot be matched safely. Include a unique `id` column when scoring the customer CSV.": "या मोहिमेत ग्राहक IDs नाहीत, त्यामुळे प्रत्यक्ष परिणाम सुरक्षितपणे जुळवता येणार नाहीत. ग्राहक CSV स्कोअर करताना वेगळे मूल्य असलेला `id` स्तंभ समाविष्ट करा.",
    "Response must contain only 0 or 1 values, or be blank for a customer without an outcome yet.": "Response मध्ये फक्त 0 किंवा 1 असावे; ज्यांचा परिणाम अद्याप उपलब्ध नाही त्यांच्यासाठी रिकामे ठेवा.",
    "Matched customers": "जुळलेले ग्राहक", "Actual response rate": "प्रत्यक्ष प्रतिसाद दर", "Accuracy": "अचूकता", "Precision": "प्रिसिजन", "Recall": "रिकॉल", "F1 score": "F1 स्कोअर", "Brier score · lower is better": "Brier स्कोअर · कमी चांगला", "ROC-AUC": "ROC-AUC",
    "Predicted vs actual response by score band": "स्कोअर गटानुसार अंदाजित आणि प्रत्यक्ष प्रतिसाद", "Actual response rate": "प्रत्यक्ष प्रतिसाद दर", "Mean predicted probability": "सरासरी अंदाजित शक्यता", "Score band (1 = lowest, 10 = highest)": "स्कोअर गट (1 = सर्वात कमी, 10 = सर्वात जास्त)", "Response rate": "प्रतिसाद दर", "Confusion matrix at the campaign cutoff": "मोहीम मर्यादेवरील confusion matrix", "Model prediction": "मॉडेलचा अंदाज", "Actual outcome": "प्रत्यक्ष परिणाम",
    "These metrics describe customers with imported outcomes. If outcomes are available only for contacted customers, the measured performance may not represent the full customer list.": "हे मोजमाप आयात केलेले परिणाम असलेल्या ग्राहकांसाठी आहेत. परिणाम फक्त संपर्क केलेल्या ग्राहकांसाठी असल्यास, ही कामगिरी संपूर्ण ग्राहक यादीचे प्रतिनिधित्व करणार नाही.",
})
TRANSLATIONS["hi"].update({
    "Customers scored": "स्कोर किए गए ग्राहक", "Actual outcomes tracked": "दर्ज वास्तविक परिणाम", "Compare campaign results": "अभियान परिणामों की तुलना", "Only campaigns with imported customer outcomes are available here.": "यहाँ केवल वे अभियान दिखते हैं जिनके वास्तविक परिणाम आयात किए गए हैं।", "Campaign response · predicted vs actual": "अभियान जवाब · अनुमानित बनाम वास्तविक", "Actual response rate": "वास्तविक जवाब दर", "Mean predicted probability": "औसत अनुमानित संभावना", "Rate": "दर", "Recorded revenue by campaign": "अभियान के अनुसार दर्ज आय", "Browse all saved campaigns": "सभी सेव अभियान देखें", "Import real offer outcomes for a saved campaign to unlock campaign-to-campaign comparisons.": "अभियानों की तुलना देखने के लिए किसी सेव अभियान के वास्तविक परिणाम आयात करें।", "Created (UTC)": "बनाया गया (UTC)", "Scored": "स्कोर किए", "Measured": "परिणाम मिले", "Actual response": "वास्तविक जवाब", "Mean predicted": "औसत अनुमान", "Recorded revenue": "दर्ज आय",
})
TRANSLATIONS["mr"].update({
    "Customers scored": "स्कोअर केलेले ग्राहक", "Actual outcomes tracked": "नोंदवलेले प्रत्यक्ष परिणाम", "Compare campaign results": "मोहिमेच्या परिणामांची तुलना", "Only campaigns with imported customer outcomes are available here.": "येथे फक्त प्रत्यक्ष परिणाम आयात केलेल्या मोहिमा दिसतात.", "Campaign response · predicted vs actual": "मोहीम प्रतिसाद · अंदाजित विरुद्ध प्रत्यक्ष", "Actual response rate": "प्रत्यक्ष प्रतिसाद दर", "Mean predicted probability": "सरासरी अंदाजित शक्यता", "Rate": "दर", "Recorded revenue by campaign": "मोहिमेनुसार नोंदवलेले उत्पन्न", "Browse all saved campaigns": "सर्व जतन केलेल्या मोहिमा पाहा", "Import real offer outcomes for a saved campaign to unlock campaign-to-campaign comparisons.": "मोहिमांची तुलना पाहण्यासाठी जतन केलेल्या मोहिमेचे प्रत्यक्ष परिणाम आयात करा.", "Created (UTC)": "तयार केले (UTC)", "Scored": "स्कोअर केले", "Measured": "परिणाम मिळाले", "Actual response": "प्रत्यक्ष प्रतिसाद", "Mean predicted": "सरासरी अंदाज", "Recorded revenue": "नोंदवलेले उत्पन्न",
})

current_language = "en"


def tr(text: str) -> str:
    """Translate a visible app label, falling back to English when not yet localized."""
    if current_language == "en":
        return text
    return TRANSLATIONS.get(current_language, {}).get(text, text)

st.set_page_config(page_title="PolicyPulse · Customer Intelligence", page_icon="🛡️", layout="wide")
st.markdown("""
<style>
:root { --ink:#f4f5f7; --muted:#a5a9b1; --red:#e50914; --red-soft:#ff3345; --panel:#18191d; --page:#090a0d; }
.stApp { background:radial-gradient(ellipse at 80% -10%,#421016 0%,transparent 36%),linear-gradient(160deg,#0b0c0f,#101116 55%,#090a0d); color:var(--ink); }
@keyframes riseIn { from { opacity:0; transform:translateY(16px); } to { opacity:1; transform:translateY(0); } }
@keyframes softGlow { 0%,100% { box-shadow:0 8px 24px #e5091438; } 50% { box-shadow:0 9px 32px #e5091470; } }
@keyframes markFloat { 0%,100% { transform:rotate(-9deg) translate3d(0,0,35px); } 50% { transform:rotate(-7deg) translate3d(-5px,-7px,35px); } }
header[data-testid="stHeader"] { background:linear-gradient(90deg,#0b0c0f,#151014 65%,#26090e); }
[data-testid="stDecoration"] { background:linear-gradient(90deg,#e50914,#ff424d,#79040b); height:3px; }
html, body, [class*="css"] { font-family:'Inter','Segoe UI',sans-serif; }
h1,h2,h3 { font-family:'Manrope','Segoe UI',sans-serif; color:var(--ink); letter-spacing:-.035em; }
.block-container { padding-top:3.2rem !important; max-width:1380px; }
.brandbar { display:flex; align-items:center; gap:.8rem; margin:0 0 1rem; color:var(--ink); font-weight:800; letter-spacing:.04em; animation:riseIn .55s cubic-bezier(.2,.75,.25,1) both; }
.brandmark { display:grid; place-items:center; width:46px; height:46px; color:#fff; background:linear-gradient(145deg,#ff3345,#8b0008); border:1px solid #ff8990; border-radius:14px; box-shadow:0 8px 28px #e5091450; transform:perspective(180px) rotateY(-10deg); animation:softGlow 3.4s ease-in-out infinite; }
.brandmark svg { width:28px; height:28px; }
.brandname { font-size:1rem; } .brandname small { display:block; color:var(--muted); font-size:.68rem; font-weight:600; letter-spacing:.11em; text-transform:uppercase; }
.hero { background:linear-gradient(115deg,#180c10 0%,#350c13 56%,#7d101c 100%); padding:2.35rem 2.6rem; border:1px solid #532129; border-radius:22px; color:white; margin:.3rem 0 1.5rem; box-shadow:0 20px 60px #0009,0 12px 38px #e5091425; position:relative; overflow:hidden; animation:riseIn .7s .08s cubic-bezier(.2,.75,.25,1) both; }
.hero-layout { display:flex; align-items:center; justify-content:space-between; gap:1.5rem; position:relative; z-index:1; }
.hero-copy { max-width:760px; }
.hero-visual { flex:0 0 240px; height:190px; display:grid; place-items:center; border:1px solid #ffffff1c; border-radius:24px; background:radial-gradient(circle at 50% 45%,#ff3b4b35,transparent 68%),linear-gradient(145deg,#ffffff0c,#00000012); box-shadow:inset 0 1px #ffffff18,0 18px 40px #0005; transform:perspective(700px) rotateY(-7deg) rotateX(3deg); }
.hero-visual svg { width:175px; height:175px; filter:drop-shadow(0 12px 22px #e5091455); animation:markFloat 6s ease-in-out infinite; }
.hero:after { content:none !important; }
.hero-kicker { text-transform:uppercase; letter-spacing:.15em; font-size:.72rem; font-weight:700; color:#ff9aa2; margin-bottom:.6rem; }
.hero h1 { color:#fff; font-size:2.4rem; margin:0 0 .45rem; }
.hero p { color:#eee0e1; font-size:1.02rem; margin:0; max-width:700px; }
.section-label { color:#ff6672; text-transform:uppercase; letter-spacing:.12em; font-weight:700; font-size:.74rem; margin:.4rem 0 .5rem; }
.tip { background:linear-gradient(145deg,#191a1f,#111216); border:1px solid #303138; border-left:4px solid var(--red); padding:.85rem 1rem; border-radius:12px; color:#d1d2d5; box-shadow:0 10px 26px #0005; }
[data-testid="stMetric"] { background:linear-gradient(145deg,#202126,#15161a); border:1px solid #33343a; padding:1rem 1.15rem; border-radius:15px; box-shadow:0 12px 26px #0005; transition:transform .28s cubic-bezier(.2,.75,.25,1),box-shadow .28s ease,border-color .28s ease; animation:riseIn .48s ease both; }
[data-testid="stMetric"]:hover,[data-testid="stVerticalBlockBorderWrapper"]:hover { transform:translateY(-4px) perspective(700px) rotateX(1deg); border-color:#783039; box-shadow:0 18px 38px #0008,0 0 20px #e5091420; }
[data-testid="stMetricLabel"] { color:var(--muted); }
[data-testid="stMetricValue"] { color:var(--ink); }
[data-testid="stSidebar"] { background:linear-gradient(180deg,#15161b,#0d0e12); border-right:1px solid #292a30; }
[data-testid="stTabs"] [role="tablist"] { gap:.55rem; border-bottom:1px solid #303138; padding:.25rem .15rem 0; }
[data-testid="stTabs"] [role="tab"] { min-height:58px; padding:.9rem 1.45rem; margin-right:.1rem; border:1px solid #303138; border-bottom:0; border-radius:13px 13px 0 0; background:linear-gradient(180deg,#1b1c21,#141519); color:#c3c5cc !important; font-size:1rem; font-weight:750; transition:transform .24s cubic-bezier(.2,.75,.25,1),background .24s ease,box-shadow .24s ease,color .24s ease; }
[data-testid="stTabs"] [role="tab"]:hover { color:white !important; background:#292a30; transform:translateY(-2px); }
[data-testid="stTabs"] [role="tab"][aria-selected="true"] { color:#fff !important; border-color:#87212a; background:linear-gradient(180deg,#391016,#211014); box-shadow:inset 0 -3px #f22b37,0 6px 20px #e5091418; }
[data-testid="stTabs"] [role="tabpanel"] { animation:riseIn .36s ease both; }
[data-testid="stVerticalBlockBorderWrapper"] { border-radius:16px; transition:transform .2s ease,box-shadow .2s ease; }
div.stButton > button, div.stDownloadButton > button, [data-testid="stFormSubmitButton"] button { border-radius:10px; font-weight:750; border:1px solid #ed2632; background:linear-gradient(135deg,#eb111c,#aa0810); color:white; box-shadow:0 8px 22px #e5091430; transition:transform .24s cubic-bezier(.2,.75,.25,1),filter .24s ease,box-shadow .24s ease; }
div.stButton > button:hover, div.stDownloadButton > button:hover, [data-testid="stFormSubmitButton"] button:hover { background:linear-gradient(135deg,#ff3341,#c10a15); color:white; transform:translateY(-2px) scale(1.01); filter:brightness(1.08); box-shadow:0 12px 28px #e5091448; }
[data-testid="stDataFrame"] { border:1px solid #303138; border-radius:13px; overflow:hidden; }
[data-testid="stWidgetLabel"] { color:#e2e3e6; }
[data-baseweb="input"] input, [data-baseweb="select"] > div { background-color:#202126; color:#f4f5f7; border-color:#3b3c43; }
[role="listbox"], [role="option"] { background:#202126; color:#f4f5f7; }
.single-result { background:linear-gradient(125deg,#1c1d23,#290a10 68%,#530b13); padding:1.5rem 1.7rem; border:1px solid #68212a; border-radius:18px; box-shadow:0 18px 45px #0008,0 0 26px #e5091417; animation:riseIn .45s cubic-bezier(.2,.75,.25,1) both; }
.single-result h2 { margin:0 0 .35rem; color:white; }
.single-result p { margin:0; color:#ddd; }
[data-testid="stProgress"] > div > div { transition:width .7s cubic-bezier(.2,.75,.25,1); }
@media (max-width: 900px) {
  .block-container { padding:2.4rem 1.25rem 1.5rem !important; }
  .hero { padding:1.8rem; }
  .hero-visual { flex-basis:190px; height:160px; }
  .hero-visual svg { width:145px; height:145px; }
  [data-testid="stTabs"] [role="tablist"] { overflow-x:auto; flex-wrap:nowrap; scrollbar-width:thin; }
  [data-testid="stTabs"] [role="tab"] { flex:0 0 auto; min-height:50px; padding:.7rem 1rem; font-size:.92rem; }
}
@media (max-width: 600px) {
  .block-container { padding:1.8rem .85rem 1rem !important; }
  .brandbar { gap:.65rem; margin-bottom:.8rem; }
  .brandmark { width:40px; height:40px; }
  .brandname { font-size:.9rem; }
  .hero { padding:1.3rem 1.15rem; border-radius:17px; margin-bottom:1rem; }
  .hero-layout { flex-direction:column; align-items:stretch; gap:1rem; }
  .hero-copy { max-width:none; }
  .hero h1 { font-size:clamp(1.7rem,7vw,2.15rem); line-height:1.12; }
  .hero p { font-size:.95rem; line-height:1.5; }
  .hero-visual { width:100%; height:112px; flex-basis:auto; border-radius:15px; transform:none; }
  .hero-visual svg { width:105px; height:105px; }
  [data-testid="stTabs"] [role="tablist"] { gap:.35rem; }
  [data-testid="stTabs"] [role="tab"] { min-height:44px; padding:.55rem .8rem; font-size:.82rem; border-radius:10px 10px 0 0; }
  [data-testid="stMetric"] { padding:.8rem; }
  .single-result { padding:1.1rem; }
  .single-result h2 { font-size:1.35rem; }
  [data-testid="stPlotlyChart"] { overflow-x:auto; }
  [data-testid="stDataFrame"] { max-width:100%; }
}
@media (prefers-reduced-motion: reduce) {
  *, *::before, *::after { scroll-behavior:auto !important; animation-duration:.01ms !important; animation-iteration-count:1 !important; transition-duration:.01ms !important; }
}
</style>
""", unsafe_allow_html=True)

language_options = ["English", "हिन्दी", "मराठी"]
selected_language = st.sidebar.selectbox("Language / भाषा", language_options, key="interface_language")
current_language = {"English": "en", "हिन्दी": "hi", "मराठी": "mr"}[selected_language]

st.markdown(f'<div class="brandbar"><span class="brandmark"><svg viewBox="0 0 32 32" role="img" aria-label="PolicyPulse"><path d="M16 2.8 27 7v8.3c0 7-4.7 11.9-11 14-6.3-2.1-11-7-11-14V7z" fill="none" stroke="white" stroke-width="1.8"/><path d="M7.5 16h5l2.3-5 3.1 10 2.2-5h4.4" fill="none" stroke="#ffd1d4" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/></svg></span><span class="brandname">POLICYPULSE<small>{tr("PolicyPulse · Customer intelligence")}</small></span></div>', unsafe_allow_html=True)
st.markdown(f"""
<section class="hero">
  <div class="hero-layout">
    <div class="hero-copy">
      <div class="hero-kicker">{tr("PolicyPulse · Customer intelligence")}</div>
      <h1>{tr("Discover your next policy yes.")}</h1>
      <p>{tr("Score a customer list in one go, or enter one customer's details for a quick offer-response estimate.")}</p>
    </div>
    <div class="hero-visual" aria-hidden="true">
      <svg viewBox="0 0 220 220" role="img">
        <defs><linearGradient id="shieldFill" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#ff5964" stop-opacity=".3"/><stop offset="1" stop-color="#e50914" stop-opacity=".04"/></linearGradient></defs>
        <circle cx="110" cy="110" r="91" fill="none" stroke="#ff8790" stroke-opacity=".2" stroke-width="1.5" stroke-dasharray="4 8"/>
        <circle cx="110" cy="110" r="72" fill="none" stroke="#ff5260" stroke-opacity=".3" stroke-width="1"/>
        <path d="M110 34 166 55v43c0 40-24 69-56 87-32-18-56-47-56-87V55z" fill="url(#shieldFill)" stroke="#ff9aa1" stroke-width="3"/>
        <path d="M69 111h25l11-23 16 48 12-25h20" fill="none" stroke="#fff" stroke-width="5" stroke-linecap="round" stroke-linejoin="round"/>
        <circle cx="110" cy="110" r="5" fill="#fff"/>
      </svg>
    </div>
  </div>
</section>
""", unsafe_allow_html=True)

if not MODEL_PATH.exists():
    st.error(tr("The trained model was not found. Run `python train_model.py` from the project folder first."))
    st.stop()

@st.cache_resource
def load_model(path: str):
    return joblib.load(path)


@st.cache_resource
def initialize_database():
    source_csv = ROOT / "Data" / "data.csv"
    if source_csv.exists():
        return import_source_dataset(source_csv)
    return 0


def prepare_model_features(customer_rows: pd.DataFrame) -> pd.DataFrame:
    """Keep scoring inputs consistent with the feature engineering used in training."""
    features = customer_rows.drop(
        columns=["Response", "id", "response_probability", "predicted_response", "priority_rank"],
        errors="ignore",
    ).copy()
    features["Licensed_and_previously_insured"] = (
        features["Driving_License"].astype(str)
        + "_"
        + features["Previously_Insured"].astype(str)
    )
    return features


@st.cache_data
def load_reference_profiles(path: str) -> tuple[dict, dict]:
    """Get typical and alternative feature values for local what-if explanations."""
    source = pd.read_csv(path, usecols=lambda column: column in REQUIRED_FEATURES)
    typical, alternatives = {}, {}
    continuous_fields = {"Age", "Annual_Premium", "Vintage"}
    for feature in REQUIRED_FEATURES:
        values = source[feature].dropna()
        if values.empty:
            continue
        counts = values.value_counts()
        typical[feature] = values.median() if feature in continuous_fields else counts.index[0]
        alternatives[feature] = counts.index[1] if len(counts) > 1 else typical[feature]
    return typical, alternatives


def explain_customer_score(
    customer_row: pd.DataFrame,
    current_probability: float,
    predictor,
    typical_values: dict,
    alternate_values: dict,
    feature_names: list[str],
) -> pd.DataFrame:
    """Estimate one-feature-at-a-time score changes against typical profile values."""
    rows = []
    for feature in feature_names:
        if feature not in customer_row.columns or feature not in typical_values:
            continue
        current_value = customer_row.iloc[0][feature]
        comparison_value = typical_values[feature]
        if current_value == comparison_value:
            comparison_value = alternate_values.get(feature, comparison_value)
        if current_value == comparison_value:
            continue

        what_if = customer_row.copy()
        what_if.loc[what_if.index[0], feature] = comparison_value
        comparison_probability = float(predictor.predict_proba(prepare_model_features(what_if))[0, 1])
        change_points = (current_probability - comparison_probability) * 100
        rows.append({
            "Feature": feature.replace("_", " "),
            "Customer value": current_value,
            "Compared with": comparison_value,
            "Score change": change_points,
            "Direction": "Raises score" if change_points > 0 else "Lowers score" if change_points < 0 else "No change",
        })
    if not rows:
        return pd.DataFrame(columns=["Feature", "Customer value", "Compared with", "Score change", "Direction"])
    return pd.DataFrame(rows).sort_values("Score change", key=lambda values: values.abs(), ascending=False)


def apply_suggested_threshold(value: float) -> None:
    """Apply a call-capacity recommendation before Streamlit redraws the slider."""
    st.session_state["response_threshold"] = float(value)


model = load_model(str(MODEL_PATH))
source_rows_imported = initialize_database()

with st.sidebar:
    st.markdown(f"### 🎛 {tr('Campaign setup')}")
    campaign_name = st.text_input(tr("Campaign name"), value="Insurance cross-sell")
    threshold = st.slider(tr("Response probability cutoff"), min_value=0.0, max_value=1.0, value=0.5, step=0.01, key="response_threshold")
    st.caption(tr("Raise the cutoff for a shorter, higher-confidence call list. Lower it to reach more potential buyers."))
    call_capacity = st.number_input(tr("Team call capacity (customers)"), min_value=1, max_value=1_000_000, value=100, step=10)
    st.caption(tr("The app will suggest a score cutoff and shortlist for this many calls."))
    uploaded = st.file_uploader(tr("Upload customer CSV"), type=["csv"])
    with st.expander(tr("What should my file include?")):
        st.caption(", ".join(sorted(REQUIRED_FEATURES)))
        st.caption(tr("id is optional. Existing Response values are ignored during scoring."))

tab_score, tab_single, tab_history, tab_model = st.tabs([tr("Customer list"), tr("Single customer"), tr("Campaign history"), tr("Model overview")])

with tab_score:
    if uploaded is None:
        st.markdown(f'<div class="section-label">{tr("Your campaign starts here")}</div>', unsafe_allow_html=True)
        welcome, steps = st.columns([1.25, 1])
        with welcome:
            st.markdown(f"### {tr('Make every outreach count')}")
            st.write(tr("Upload a customer list and estimate each customer's likelihood of accepting a policy offer. Explore score patterns, choose an outreach cutoff, and export a prioritized list."))
            st.markdown(f'<div class="tip"><b>{tr("Quick tip")}</b><br>{tr("Start with a small CSV to explore the scores. Then adjust the cutoff until the priority list fits your campaign capacity.")}</div>', unsafe_allow_html=True)
        with steps:
            st.markdown(f"### {tr('Three simple steps')}")
            st.markdown(f"**01 · {tr('Upload')}**  &nbsp; {tr('Add a customer CSV in the sidebar.')}\n\n**02 · {tr('Explore')}**  &nbsp; {tr('Tune the cutoff and inspect the score patterns.')}\n\n**03 · {tr('Activate')}**  &nbsp; {tr('Download the ranked list for your campaign.')}")
            sample_path = ROOT / "sample_data" / "sample_customers.csv"
            if sample_path.exists():
                st.download_button(
                    tr("Download sample customer CSV"),
                    data=sample_path.read_bytes(),
                    file_name="sample_customers.csv",
                    mime="text/csv",
                    use_container_width=True,
                )
        with st.expander(tr("Preview the expected file format")):
            st.code("Gender,Age,Driving_License,Region_Code,Previously_Insured,Vehicle_Age,Vehicle_Damage,Annual_Premium,Policy_Sales_Channel,Vintage\nFemale,35,1,28,0,1-2 Year,Yes,32000,26,150", language="csv")
        st.markdown(f"#### {tr('How your data becomes a prediction')}")
        flow = go.Figure(go.Sankey(
            arrangement="fixed",
            node=dict(label=[tr("Customer data"), tr("Prepare features"), tr("Trained model"), tr("Offer response score"), tr("Prioritized call list")],
                      x=[0.02, 0.27, 0.52, 0.76, 0.98], y=[0.5]*5,
                      pad=22, thickness=18, color=["#70202a", "#a51a26", "#e50914", "#f04a54", "#ff7880"],
                      line=dict(color="white", width=1)),
            link=dict(source=[0,1,2,3], target=[1,2,3,4], value=[1,1,1,1], color=["rgba(23,74,126,.18)","rgba(38,135,154,.18)","rgba(8,127,140,.2)","rgba(233,154,87,.25)"]))
        )
        flow.update_layout(height=170, margin=dict(l=5,r=5,t=8,b=8), paper_bgcolor="rgba(0,0,0,0)", font=dict(size=12,color="#f4f5f7"))
        st.plotly_chart(flow, use_container_width=True, config={"displayModeBar": False})
    else:
        try:
            customers = pd.read_csv(uploaded)
        except Exception as exc:
            st.error(f"{tr('Could not read this CSV:')} {exc}")
            st.stop()
        missing = REQUIRED_FEATURES - set(customers.columns)
        if missing:
            st.error(tr("Missing required columns:") + " " + ", ".join(sorted(missing)))
            st.stop()
        if customers.empty:
            st.warning(tr("The uploaded CSV has no customer rows."))
            st.stop()

        features = prepare_model_features(customers)
        try:
            probabilities = model.predict_proba(features)[:, 1]
        except Exception as exc:
            st.error(f"{tr('Could not score these records. Check that the column values match the expected format. Details:')} {exc}")
            st.stop()

        scored = customers.copy()
        scored["response_probability"] = probabilities
        scored["predicted_response"] = (probabilities >= threshold).astype(int)
        n_positive = int(scored["predicted_response"].sum())
        recommendation_count = min(int(call_capacity), len(scored))
        capacity_list = scored.sort_values("response_probability", ascending=False).head(recommendation_count).copy()
        capacity_cutoff = float(capacity_list["response_probability"].iloc[-1])
        capacity_list.insert(0, "priority_rank", range(1, len(capacity_list) + 1))
        col1, col2, col3, col4 = st.columns(4)
        col1.metric(tr("Customers scored"), f"{len(scored):,}")
        col2.metric(tr("Prioritize for outreach"), f"{n_positive:,}")
        col3.metric(tr("Share above cutoff"), f"{n_positive / len(scored):.1%}")
        col4.metric(tr("Estimated offer accepts"), f"{probabilities.sum():,.1f}", help=tr("Sum of customer response probabilities. This is an estimate, not a count of confirmed acceptances."))
        st.info(f"**{tr('Call-list helper')}:** {tr('For a team capacity of')} {recommendation_count:,}, {tr('the top-scored shortlist cutoff is')} **{capacity_cutoff:.1%}**.")
        st.button(
            tr("Apply capacity-based cutoff"),
            key="apply_capacity_cutoff",
            on_click=apply_suggested_threshold,
            args=(capacity_cutoff,),
            help=tr("Set the sidebar cutoff to the score of the last customer in your capacity-sized shortlist."),
        )

        st.markdown(f'<div class="section-label">{tr("Campaign snapshot")}</div>', unsafe_allow_html=True)
        left, right = st.columns([1.1, 0.9])
        with left:
            st.subheader(tr("Where are your prospects?"))
            fig, ax = plt.subplots(figsize=(7, 3.8))
            ax.set_facecolor("#17181d")
            fig.patch.set_facecolor("#17181d")
            ax.hist(probabilities, bins=25, color="#e50914", alpha=0.92, edgecolor="#34353c", linewidth=.7)
            ax.axvline(threshold, color="#ffb34d", linewidth=2.5, linestyle="--", label=f"{tr('Your cutoff')} · {threshold:.0%}")
            ax.set_xlabel(tr("Predicted likelihood of response"), color="#c4c6cc")
            ax.set_ylabel(tr("Customers"), color="#c4c6cc")
            ax.spines[["top", "right", "left"]].set_visible(False)
            ax.spines["bottom"].set_color("#41424a")
            ax.tick_params(colors="#b2b4bb", length=0, pad=7)
            ax.grid(axis="y", color="#303138", linewidth=.8)
            ax.set_axisbelow(True)
            legend = ax.legend(frameon=False, loc="upper right")
            for legend_text in legend.get_texts():
                legend_text.set_color("#e4e5e8")
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)
        with right:
            st.subheader(tr("Prospect mix"))
            bands = pd.cut(scored["response_probability"], bins=[-0.001, 0.25, 0.5, 0.75, 1.001], labels=["0–25%", "25–50%", "50–75%", "75–100%"])
            band_counts = bands.value_counts(sort=False).rename_axis(tr("Probability band")).rename(tr("Customers"))
            band_frame = band_counts.to_frame()
            st.bar_chart(band_frame, color="#e50914")
            st.caption(tr("Customers are grouped into probability bands to help you see the shape of this campaign list."))

        st.markdown(f'<div class="section-label">{tr("Ready for your team")}</div>', unsafe_allow_html=True)
        st.subheader(tr("Your priority call list"))
        display = scored.sort_values("response_probability", ascending=False)
        display["response_probability"] = display["response_probability"].map(lambda value: f"{value:.1%}")
        st.dataframe(display, width="stretch", hide_index=True)
        with st.expander(tr("Why did this customer get this score?")):
            selected_customer_number = st.selectbox(
                tr("Choose a scored customer"),
                range(len(customers)),
                format_func=lambda row_number: (
                    f"ID {customers.iloc[row_number]['id']} · "
                    if "id" in customers.columns else f"Row {row_number + 1} · "
                ) + f"{probabilities[row_number]:.1%} estimated offer acceptance",
                key="customer_to_explain",
            )
            st.caption(tr("One feature is changed at a time to a typical value from the source dataset. These what-if changes describe model sensitivity; they are not causal explanations."))
            if FEATURE_IMPORTANCE_PATH.exists() and (ROOT / "Data" / "data.csv").exists():
                top_features = pd.read_csv(FEATURE_IMPORTANCE_PATH)["feature"].tolist()
                top_features = [feature for feature in top_features if feature in REQUIRED_FEATURES][:6]
                typical, alternatives = load_reference_profiles(str(ROOT / "Data" / "data.csv"))
                local_reasons = explain_customer_score(
                    customers.iloc[[selected_customer_number]],
                    float(probabilities[selected_customer_number]),
                    model,
                    typical,
                    alternatives,
                    top_features,
                )
                if local_reasons.empty:
                    st.caption(tr("No feature comparisons were available for this customer."))
                else:
                    local_reasons["Score change"] = local_reasons["Score change"].map(lambda value: f"{value:+.1f} pp")
                    st.dataframe(local_reasons, hide_index=True, use_container_width=True)
            else:
                st.caption(tr("Local feature comparisons need the source dataset and feature-importance file."))
        export = scored.sort_values("response_probability", ascending=False)
        csv_bytes = export.to_csv(index=False).encode("utf-8")
        priority_csv = capacity_list.to_csv(index=False).encode("utf-8")
        action_col, download_col, priority_col = st.columns([1, 1, 1.2])
        with action_col:
            if st.button(tr("Save campaign to database"), type="primary", width="stretch"):
                try:
                    run_id = save_campaign(
                        campaign_name,
                        uploaded.name,
                        threshold,
                        customers,
                        probabilities,
                        scored["predicted_response"].to_numpy(),
                    )
                    st.success(f"{tr('Campaign saved to the local database')} (run #{run_id}). {tr('Open Campaign history to review it.')}")
                except Exception as exc:
                    st.error(f"Could not save this campaign: {exc}")
        with download_col:
            st.download_button(tr("Download scored CSV"), data=csv_bytes, file_name="scored_customers.csv", mime="text/csv", type="primary", width="stretch")
        with priority_col:
            st.download_button(tr("Download capacity shortlist"), data=priority_csv, file_name="capacity_priority_list.csv", mime="text/csv", type="primary", width="stretch")

with tab_single:
    st.markdown(f'<div class="section-label">{tr("Quick customer check")}</div>', unsafe_allow_html=True)
    st.subheader(tr("Enter one customer's details"))
    st.caption(tr("Fill in the customer and vehicle information to estimate whether they may accept the insurance offer."))

    with st.form("single_customer_form", border=True):
        left_fields, right_fields = st.columns(2)
        with left_fields:
            gender = st.selectbox(tr("Gender"), ["Female", "Male"], format_func=tr)
            age = st.number_input(tr("Age"), min_value=18, max_value=100, value=35, step=1)
            driving_license = st.checkbox(tr("Has a valid driving license"), value=True)
            region_code = st.number_input(tr("Region code"), min_value=0.0, max_value=60.0, value=28.0, step=1.0)
            previously_insured = st.checkbox(tr("Previously insured"), value=False)
        with right_fields:
            vehicle_age = st.selectbox(tr("Vehicle age"), ["< 1 Year", "1-2 Year", "> 2 Years"], index=1)
            vehicle_damage = st.selectbox(tr("Vehicle had damage before"), ["Yes", "No"], format_func=tr)
            annual_premium = st.number_input(tr("Annual premium"), min_value=0.0, max_value=1_000_000.0, value=32000.0, step=1000.0)
            sales_channel = st.number_input(tr("Policy sales channel"), min_value=0.0, max_value=200.0, value=26.0, step=1.0)
            vintage = st.number_input(tr("Customer relationship (days)"), min_value=0, max_value=500, value=150, step=1)

        predict_one = st.form_submit_button(tr("Predict offer response"), type="primary", use_container_width=True)

    if predict_one:
        # Build the same feature columns used when the model was trained.
        single_customer = pd.DataFrame([{
            "Gender": gender,
            "Age": age,
            "Driving_License": int(driving_license),
            "Region_Code": region_code,
            "Previously_Insured": int(previously_insured),
            "Vehicle_Age": vehicle_age,
            "Vehicle_Damage": vehicle_damage,
            "Annual_Premium": annual_premium,
            "Policy_Sales_Channel": sales_channel,
            "Vintage": vintage,
        }])
        single_customer["Licensed_and_previously_insured"] = (
            single_customer["Driving_License"].astype(str)
            + "_"
            + single_customer["Previously_Insured"].astype(str)
        )
        try:
            probability = float(model.predict_proba(single_customer)[0, 1])
            if probability >= threshold:
                st.markdown(
                    f'<div class="single-result"><h2>Likely to accept · {probability:.1%}</h2><p>Estimated offer acceptance is above your current {threshold:.0%} cutoff.</p></div>',
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    f'<div class="single-result"><h2>Less likely to accept · {probability:.1%}</h2><p>Estimated offer acceptance is below your current {threshold:.0%} cutoff.</p></div>',
                    unsafe_allow_html=True,
                )
            st.progress(probability, text="Estimated chance of accepting the offer")
            st.caption("This is a model estimate based on historical offer responses, not a guarantee of what the customer will choose.")
            if FEATURE_IMPORTANCE_PATH.exists() and (ROOT / "Data" / "data.csv").exists():
                top_features = pd.read_csv(FEATURE_IMPORTANCE_PATH)["feature"].tolist()
                top_features = [feature for feature in top_features if feature in REQUIRED_FEATURES][:6]
                typical, alternatives = load_reference_profiles(str(ROOT / "Data" / "data.csv"))
                local_reasons = explain_customer_score(
                    single_customer, probability, model, typical, alternatives, top_features
                )
                st.markdown("#### Why this score?")
                st.caption("Each comparison changes one feature to a typical source-data value and keeps the others fixed. This shows model sensitivity, not cause and effect.")
                if local_reasons.empty:
                    st.caption("No feature comparisons were available for this profile.")
                else:
                    local_reasons["Score change"] = local_reasons["Score change"].map(lambda value: f"{value:+.1f} pp")
                    st.dataframe(local_reasons, hide_index=True, use_container_width=True)
        except Exception as exc:
            st.error(f"Could not score this customer. Check the entered values. Details: {exc}")

with tab_history:
    st.subheader(tr("Saved campaigns"))
    st.caption(f"Source customers and scored campaign runs are stored locally in `{DB_PATH}`.")
    if source_rows_imported:
        st.success(f"Imported {source_rows_imported:,} original customer records from the project CSV into the database.")
    history = list_campaigns()
    if history.empty:
        st.info("No campaigns saved yet. Score a customer file, then select ‘Save campaign to database’ to build your history.")
    else:
        campaign_summary = campaign_outcome_summaries()
        campaigns_with_outcomes = campaign_summary[campaign_summary["outcome_count"] > 0]
        revenue_total = campaign_summary["recorded_revenue"].sum(min_count=1)
        overview = st.columns(4)
        overview[0].metric(tr("Saved campaigns"), f"{len(history):,}")
        overview[1].metric(tr("Customers scored"), f"{int(history['customer_count'].sum()):,}")
        overview[2].metric(tr("Actual outcomes tracked"), f"{int(campaign_summary['outcome_count'].sum()):,}")
        overview[3].metric(tr("Recorded revenue"), f"{revenue_total:,.0f}" if pd.notna(revenue_total) else "—")

        if not campaigns_with_outcomes.empty:
            campaign_labels = {
                int(row.run_id): f"#{int(row.run_id)} · {row.campaign_name}"
                for row in campaigns_with_outcomes.itertuples()
            }
            label_to_id = {label: run_id for run_id, label in campaign_labels.items()}
            comparison_options = list(campaign_labels.values())
            selected_labels = st.multiselect(
                tr("Compare campaign results"),
                options=comparison_options,
                default=comparison_options[:min(5, len(comparison_options))],
                help=tr("Only campaigns with imported customer outcomes are available here."),
            )
            compared = campaigns_with_outcomes[
                campaigns_with_outcomes["run_id"].isin([label_to_id[label] for label in selected_labels])
            ].sort_values("run_id")
            if not compared.empty:
                compared = compared.copy()
                compared["Campaign"] = compared["run_id"].map(campaign_labels)
                comparison_chart = go.Figure()
                comparison_chart.add_trace(go.Bar(
                    name=tr("Actual response rate"), x=compared["Campaign"], y=compared["actual_response_rate"],
                    marker_color="#e50914", customdata=compared["outcome_count"],
                    hovertemplate="%{x}<br>Actual response: %{y:.1%}<br>Measured customers: %{customdata:,}<extra></extra>",
                ))
                comparison_chart.add_trace(go.Bar(
                    name=tr("Mean predicted probability"), x=compared["Campaign"], y=compared["mean_predicted_probability"],
                    marker_color="#62d9ca",
                    hovertemplate="%{x}<br>Mean predicted: %{y:.1%}<extra></extra>",
                ))
                comparison_chart.update_layout(
                    template="plotly_dark", title=tr("Campaign response · predicted vs actual"),
                    barmode="group", yaxis=dict(title=tr("Rate"), range=[0, 1], tickformat=".0%", gridcolor="#34353d"),
                    xaxis=dict(title="", gridcolor="#34353d"), height=390,
                    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(20,21,26,.85)",
                    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                    margin=dict(l=20, r=20, t=75, b=65), font=dict(color="#f4f5f7"),
                )
                st.plotly_chart(comparison_chart, use_container_width=True, config={"displayModeBar": False})

                revenue_campaigns = compared[compared["revenue_count"] > 0]
                if not revenue_campaigns.empty:
                    revenue_chart = go.Figure(go.Bar(
                        x=revenue_campaigns["Campaign"], y=revenue_campaigns["recorded_revenue"],
                        marker_color="#ff9a5c",
                        hovertemplate="%{x}<br>Recorded revenue: %{y:,.2f}<extra></extra>",
                    ))
                    revenue_chart.update_layout(
                        template="plotly_dark", title=tr("Recorded revenue by campaign"),
                        yaxis=dict(title="Revenue", gridcolor="#34353d"), xaxis=dict(title=""), height=320,
                        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(20,21,26,.85)",
                        margin=dict(l=20, r=20, t=65, b=60), font=dict(color="#f4f5f7"),
                    )
                    st.plotly_chart(revenue_chart, use_container_width=True, config={"displayModeBar": False})

                comparison_table = compared[[
                    "Campaign", "created_at", "customer_count", "outcome_count", "actual_response_rate",
                    "mean_predicted_probability", "recorded_revenue",
                ]].rename(columns={
                    "created_at": tr("Created (UTC)"), "customer_count": tr("Scored"), "outcome_count": tr("Measured"),
                    "actual_response_rate": tr("Actual response"), "mean_predicted_probability": tr("Mean predicted"),
                    "recorded_revenue": tr("Recorded revenue"),
                })
                st.dataframe(comparison_table.style.format({
                    tr("Actual response"): "{:.1%}", tr("Mean predicted"): "{:.1%}", tr("Recorded revenue"): "{:,.2f}",
                }), width="stretch", hide_index=True)
        else:
            st.info(tr("Import real offer outcomes for a saved campaign to unlock campaign-to-campaign comparisons."))

        with st.expander(tr("Browse all saved campaigns")):
            st.dataframe(
                history.rename(columns={
                    "run_id": "Run", "campaign_name": "Campaign", "source_file": "Source file",
                    "created_at": "Created (UTC)", "probability_threshold": "Cutoff",
                    "customer_count": "Customers", "predicted_responder_count": "Prioritized",
                }),
                width="stretch",
                hide_index=True,
            )
        run_options = history["run_id"].astype(int).tolist()
        selected_run = st.selectbox(
            "Explore a saved campaign",
            run_options,
            format_func=lambda run_id: f"#{run_id} · {history.loc[history['run_id'] == run_id, 'campaign_name'].iloc[0]}",
        )
        saved_records = load_campaign(selected_run)
        if not saved_records.empty:
            st.markdown(f"#### {tr('Import actual campaign outcomes')}")
            st.caption(tr("Fill in actual offer results for this campaign's customer IDs. Response: 1 = accepted, 0 = did not accept. Revenue is optional and must be non-negative."))
            has_customer_ids = "id" in saved_records.columns and saved_records["id"].notna().any()
            if has_customer_ids:
                template = saved_records.loc[saved_records["id"].notna(), ["id"]].head(20).copy()
                template["Response"] = ""
                template["Revenue"] = ""
                st.download_button(
                    tr("Download outcome CSV template"),
                    data=template.to_csv(index=False).encode("utf-8"),
                    file_name=f"campaign_{selected_run}_outcomes_template.csv",
                    mime="text/csv",
                    key=f"outcome_template_{selected_run}",
                )
                outcomes_file = st.file_uploader(tr("Outcome CSV"), type=["csv"], key=f"outcomes_{selected_run}")
            else:
                outcomes_file = None
                st.warning(tr("This campaign has no customer IDs, so actual outcomes cannot be matched safely. Include a unique `id` column when scoring the customer CSV."))
            if outcomes_file is not None:
                try:
                    outcomes_data = pd.read_csv(outcomes_file, dtype={"id": "string"})
                    if st.button(tr("Match outcomes to this campaign"), key=f"match_{selected_run}", type="primary"):
                        matched, unmatched = update_campaign_outcomes(selected_run, outcomes_data)
                        if matched == 0:
                            st.warning("No customer IDs matched this campaign. Check that the outcome file IDs match the uploaded customer list.")
                        else:
                            st.success(f"{tr('Matched customers')}: {matched:,} · {unmatched:,} unmatched")
                            st.rerun()
                except Exception as exc:
                    st.error(f"Could not read the outcome file: {exc}")

            observed = saved_records.dropna(subset=["actual_response"]).copy()
            if not observed.empty:
                observed["actual_response"] = observed["actual_response"].astype(int)
                y_actual = observed["actual_response"]
                y_predicted = observed["predicted_response"].astype(int)
                y_probability = observed["response_probability"].astype(float)
                st.markdown(f"#### {tr('Results against actual outcomes')}")
                outcome_metrics = st.columns(4)
                outcome_metrics[0].metric(tr("Matched customers"), f"{len(observed):,}")
                outcome_metrics[1].metric(tr("Actual response rate"), f"{y_actual.mean():.1%}")
                outcome_metrics[2].metric(tr("Accuracy"), f"{accuracy_score(y_actual, y_predicted):.1%}")
                outcome_metrics[3].metric(tr("Precision"), f"{precision_score(y_actual, y_predicted, zero_division=0):.1%}")
                outcome_metrics = st.columns(4)
                outcome_metrics[0].metric(tr("Recall"), f"{recall_score(y_actual, y_predicted, zero_division=0):.1%}")
                outcome_metrics[1].metric(tr("F1 score"), f"{f1_score(y_actual, y_predicted, zero_division=0):.3f}")
                outcome_metrics[2].metric(tr("Brier score · lower is better"), f"{brier_score_loss(y_actual, y_probability):.3f}")
                if y_actual.nunique() > 1:
                    outcome_metrics[3].metric(tr("ROC-AUC"), f"{roc_auc_score(y_actual, y_probability):.3f}")
                    st.caption(f"PR-AUC: {average_precision_score(y_actual, y_probability):.3f}")
                else:
                    outcome_metrics[3].metric(tr("ROC-AUC"), "N/A")
                    st.caption("ROC-AUC and PR-AUC need both accepted and not-accepted customers among the imported outcomes.")
                top_n = max(1, math.ceil(len(observed) * 0.10))
                top_rate = y_actual.iloc[:top_n].mean()
                baseline_rate = y_actual.mean()
                lift = top_rate / baseline_rate if baseline_rate > 0 else float("nan")
                metric_a, metric_b = st.columns(2)
                metric_a.metric("Top 10% response rate", f"{top_rate:.1%}", help=f"Actual conversion among the {top_n:,} highest-scored matched customers")
                metric_b.metric("Top 10% lift over baseline", f"{lift:.2f}×" if pd.notna(lift) else "N/A")
                if observed["actual_revenue"].notna().any():
                    st.metric("Recorded revenue", f"{observed['actual_revenue'].sum():,.2f}")
                # Score bands reveal both ranking lift and whether probabilities track reality.
                ranked = observed.copy()
                band_count = min(10, len(ranked))
                ranked["Score band"] = pd.qcut(
                    ranked["response_probability"].rank(method="first"),
                    q=band_count, labels=False,
                ) + 1
                score_bands = ranked.groupby("Score band", observed=True).agg(
                    predicted_probability=("response_probability", "mean"),
                    actual_response_rate=("actual_response", "mean"),
                    customer_count=("actual_response", "size"),
                ).reset_index()
                band_chart = go.Figure()
                band_chart.add_trace(go.Bar(
                    x=score_bands["Score band"], y=score_bands["actual_response_rate"],
                    name="Actual response rate", marker_color="#e50914",
                    customdata=score_bands["customer_count"],
                    hovertemplate="Score band %{x}<br>Actual response: %{y:.1%}<br>Customers: %{customdata}<extra></extra>",
                ))
                band_chart.add_trace(go.Scatter(
                    x=score_bands["Score band"], y=score_bands["predicted_probability"],
                    name="Mean predicted probability", mode="lines+markers",
                    line=dict(color="#62d9ca", width=3), marker=dict(size=8),
                    hovertemplate="Score band %{x}<br>Mean predicted: %{y:.1%}<extra></extra>",
                ))
                band_chart.update_layout(
                    template="plotly_dark", title=tr("Predicted vs actual response by score band"),
                    xaxis=dict(title=tr("Score band (1 = lowest, 10 = highest)"), dtick=1, gridcolor="#34353d"),
                    yaxis=dict(title=tr("Response rate"), range=[0, 1], tickformat=".0%", gridcolor="#34353d"),
                    barmode="group", height=390,
                    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(20,21,26,.85)",
                    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                    margin=dict(l=20, r=20, t=80, b=55), font=dict(color="#f4f5f7"),
                )
                st.plotly_chart(band_chart, use_container_width=True, config={"displayModeBar": False})

                matrix = confusion_matrix(y_actual, y_predicted, labels=[0, 1])
                matrix_chart = go.Figure(go.Heatmap(
                    z=matrix, x=["Predicted no", "Predicted yes"], y=["Actual no", "Actual yes"],
                    colorscale=[[0, "#221216"], [0.5, "#9e1825"], [1, "#ff5360"]],
                    text=matrix, texttemplate="%{text}", textfont={"size": 20, "color": "white"},
                    hovertemplate="%{y} · %{x}<br>Customers: %{z:,}<extra></extra>", showscale=False,
                ))
                matrix_chart.update_layout(
                    template="plotly_dark", title=tr("Confusion matrix at the campaign cutoff"),
                    xaxis=dict(title=tr("Model prediction")), yaxis=dict(title=tr("Actual outcome"), autorange="reversed"),
                    height=330, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(20,21,26,.85)",
                    margin=dict(l=20, r=20, t=65, b=45), font=dict(color="#f4f5f7"),
                )
                st.plotly_chart(matrix_chart, use_container_width=True, config={"displayModeBar": False})
                st.caption(tr("These metrics describe customers with imported outcomes. If outcomes are available only for contacted customers, the measured performance may not represent the full customer list."))

            st.markdown("#### Saved priority list")
            st.dataframe(saved_records, width="stretch", hide_index=True)
            st.download_button(
                "Download saved campaign CSV",
                data=saved_records.to_csv(index=False).encode("utf-8"),
                file_name=f"campaign_{selected_run}_scored_customers.csv",
                mime="text/csv",
            )

with tab_model:
    st.subheader(tr("How the predictor performs"))
    st.write(tr("The selected model is the Random Forest saved from the comparison of Logistic Regression, Decision Tree, and Random Forest. Evaluation below uses a held-out test set; it is not a guarantee of future campaign performance."))
    if METRICS_PATH.exists():
        metrics = pd.read_csv(METRICS_PATH, index_col=0)
        st.dataframe(metrics.style.format("{:.3f}"), width="stretch")
        metric_colors = {
            "accuracy": "#ff5360", "precision": "#ff9a5c", "recall": "#ffc857",
            "f1": "#ca72ff", "roc_auc": "#55d6be", "pr_auc": "#6ca8ff",
        }
        performance = go.Figure()
        for metric_name, color in metric_colors.items():
            if metric_name in metrics.columns:
                performance.add_trace(go.Bar(
                    name=metric_name.replace("_", " ").title(),
                    x=metrics.index,
                    y=metrics[metric_name],
                    marker_color=color,
                    hovertemplate="%{x}<br>" + metric_name.replace("_", " ").title() + ": %{y:.1%}<extra></extra>",
                ))
        performance.update_layout(
            template="plotly_dark", title=tr("Model performance comparison"),
            barmode="group", height=430, yaxis=dict(title="Score", range=[0, 1], tickformat=".0%", gridcolor="#34353d"),
            xaxis=dict(title="", gridcolor="#34353d"),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(20,21,26,.85)",
            margin=dict(l=20,r=20,t=80,b=20), font=dict(color="#f4f5f7"),
        )
        st.plotly_chart(performance, use_container_width=True, config={"displayModeBar": False})
        # Plot the saved held-out ROC-AUC scores; do not fabricate full ROC curves.
        if "roc_auc" in metrics.columns:
            roc_scores = metrics["roc_auc"].dropna().sort_values()
            if not roc_scores.empty:
                roc_chart = go.Figure(go.Bar(
                    x=roc_scores.values, y=roc_scores.index, orientation="h",
                    marker=dict(color=roc_scores.values, colorscale=[[0, "#74151d"], [0.6, "#e50914"], [1, "#ff9a5c"]]),
                    text=[f"{value:.3f}" for value in roc_scores.values], textposition="outside",
                    hovertemplate="%{y}<br>ROC-AUC: %{x:.3f}<extra></extra>",
                ))
                roc_chart.add_vline(x=0.5, line_dash="dash", line_color="#c6c7cc", annotation_text="Random baseline")
                roc_chart.update_layout(
                    template="plotly_dark", title=tr("ROC-AUC comparison · held-out test"),
                    xaxis=dict(title="ROC-AUC (higher is better)", range=[0, 1.08], gridcolor="#34353d"),
                    yaxis=dict(title="", gridcolor="#34353d"), height=340,
                    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(20,21,26,.85)",
                    margin=dict(l=20, r=35, t=65, b=35), font=dict(color="#f4f5f7"),
                )
                st.plotly_chart(roc_chart, use_container_width=True, config={"displayModeBar": False})
        if {"precision", "recall"}.issubset(metrics.columns):
            tradeoff = metrics[["precision", "recall"]].dropna()
            if not tradeoff.empty:
                tradeoff_chart = go.Figure(go.Scatter(
                    x=tradeoff["recall"], y=tradeoff["precision"], mode="markers+text",
                    text=tradeoff.index, textposition="top center",
                    marker=dict(size=17, color="#ff5360", line=dict(color="#ffd1d4", width=1.5)),
                    hovertemplate="%{text}<br>Recall: %{x:.1%}<br>Precision: %{y:.1%}<extra></extra>",
                ))
                tradeoff_chart.update_layout(
                    template="plotly_dark", title=tr("Precision and recall trade-off"),
                    xaxis=dict(title="Recall", range=[0, 1], tickformat=".0%", gridcolor="#34353d"),
                    yaxis=dict(title="Precision", range=[0, 1], tickformat=".0%", gridcolor="#34353d"), height=350,
                    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(20,21,26,.85)",
                    margin=dict(l=25, r=20, t=65, b=45), font=dict(color="#f4f5f7"),
                )
                st.plotly_chart(tradeoff_chart, use_container_width=True, config={"displayModeBar": False})
    if FEATURE_IMPORTANCE_PATH.exists():
        importance = pd.read_csv(FEATURE_IMPORTANCE_PATH).head(12).sort_values("importance_mean")
        if not importance.empty:
            st.markdown(f"#### {tr('Which features carry the most signal?')}")
            importance_chart = go.Figure(go.Bar(
                x=importance["importance_mean"],
                y=importance["feature"],
                orientation="h",
                marker=dict(color=importance["importance_mean"], colorscale=[[0,"#74151d"],[0.55,"#e50914"],[1,"#ff9a5c"]], line=dict(width=0)),
                error_x=dict(type="data", array=importance["importance_std"], visible=True, color="#d7a0a4"),
                hovertemplate="%{y}<br>Importance: %{x:.4f}<extra></extra>",
            ))
            importance_chart.update_layout(
                template="plotly_dark", title=tr("Top customer features · permutation importance"),
                xaxis=dict(title="Decrease in ROC-AUC when feature is shuffled", gridcolor="#34353d", zerolinecolor="#777"),
                yaxis=dict(title="", gridcolor="#34353d"), height=440,
                paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(20,21,26,.85)",
                margin=dict(l=20,r=25,t=70,b=35), font=dict(color="#f4f5f7"),
            )
            st.plotly_chart(importance_chart, use_container_width=True, config={"displayModeBar": False})
    st.caption(tr("Use a controlled campaign test before changing channel budgets. The predictions rank likelihood; they do not establish causal effects."))


def answer_app_question(question: str) -> str:
    """Answer common app questions locally, without sending data to a service."""
    text = question.lower()
    if any(word in text for word in ("csv", "upload", "file", "sample")):
        return "To score a CSV, open **Customer list** and use the uploader in the sidebar. The file needs these columns: Gender, Age, Driving_License, Region_Code, Previously_Insured, Vehicle_Age, Vehicle_Damage, Annual_Premium, Policy_Sales_Channel, and Vintage. You can also download a sample CSV from the home screen."
    if any(word in text for word in ("single", "one customer", "manually", "manual", "profile")):
        return "Open the **Single customer** tab, enter the customer's and vehicle's details, then select **Predict offer response**. The model will show the estimated acceptance chance and whether it is above your cutoff."
    if any(word in text for word in ("cutoff", "threshold", "slider")):
        return "The cutoff slider in the sidebar controls the size of your call list. Raise it to prioritize fewer, higher-scored customers; lower it to include more customers. The probability is still an estimate from the model."
    if any(word in text for word in ("capacity", "call list", "priority", "shortlist")):
        return "Set your team's call capacity in the sidebar. The Customer list tab will show the score cutoff for the top customers that fit that capacity, let you apply it to the main cutoff, and download the capacity-sized shortlist."
    if any(word in text for word in ("why", "reason", "influence", "explain", "score")):
        return "In **Why this score?**, the app changes one feature at a time to a typical value and recalculates the score. These what-if comparisons show model sensitivity, not cause and effect."
    if "response" in text or "accept" in text or "yes" in text or "no" in text or "predict" in text:
        return "In this project, `Response = 1` means the customer accepted the insurance offer, and `Response = 0` means they did not accept it. The model predicts offer response, not whether a customer will cancel or keep a policy."
    if "history" in text or "campaign" in text or "actual" in text:
        return "After scoring a CSV, save the campaign. Open **Campaign history** to review it; upload actual outcomes with matching customer IDs to see performance metrics."
    if any(word in text for word in ("model overview", "performance", "metric", "graph", "feature")):
        return "**Model overview** shows evaluation metrics for Logistic Regression, Decision Tree, and Random Forest, along with ROC comparisons and a feature-importance chart. These are historical test results, not a guarantee of future responses."
    if "privacy" in text or "stored" in text or "database" in text or "data" in text:
        return f"Campaign data is saved in the local SQLite database `{DB_PATH.name}`. Share customer files only with authorized people. This built-in help assistant does not send your question to an external service."
    return "I can help with CSV uploads, single-customer predictions, the cutoff, campaign history, and model metrics. Which would you like to know about?"


st.markdown("---")
st.markdown("### 💬 PolicyPulse Assistant")
st.caption("Ask about app features. This built-in help assistant does not send messages to an external chatbot.")
if "app_help_messages" not in st.session_state:
    st.session_state.app_help_messages = []
if not st.session_state.app_help_messages:
    with st.chat_message("assistant"):
        st.write("Hello! Ask me about CSV scoring, single-customer predictions, call capacity, score explanations, campaign history, or the model overview.")
new_question = st.chat_input("Ask about CSV, single customer, cutoff, history…")
if new_question:
    st.session_state.app_help_messages.append({"role": "user", "content": new_question})
    st.session_state.app_help_messages.append({"role": "assistant", "content": answer_app_question(new_question)})
for message in st.session_state.app_help_messages:
    with st.chat_message(message["role"]):
        st.write(message["content"])
