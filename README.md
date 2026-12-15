Overview
Delays in emergency response are a major reason road accidents turn fatal. This project aims to reduce that delay by automatically:
Detecting whether an image/frame shows an accident,
Locating the nearest hospital, and
Alerting emergency contacts/hospital instantly with accident details and location.

Features
Binary classification of images: Accident vs Non-Accident
Custom CNN and MobileNetV2 (transfer learning) models
Evaluation using accuracy, precision, recall, F1-score and confusion matrix
Image preprocessing and augmentation with OpenCV
Location-based nearest hospital identification
Automated emergency alerts through Twilio (SMS/call)
Simple, modular code that is easy to extend (e.g., to live video)

Workflow
 Input Image / Video Frame
            │
            ▼
   Preprocessing (OpenCV)
   resize · normalize · augment
            │
            ▼
   CNN / MobileNetV2 Classifier
            │
     ┌──────┴───────┐
 Non-Accident     Accident
     │               │
   No action         ▼
              Get Location (lat, lon)
                     │
                     ▼
            Find Nearest Hospital
                     │
                     ▼
          Send Alert via Twilio (SMS/Call)
