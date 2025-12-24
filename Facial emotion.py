import torch


_original_torch_load = torch.load


def cpu_load(*args, **kwargs):
    return _original_torch_load(
        *args,
        map_location=torch.device('cpu'),              
        **{k: v for k, v in kwargs.items() if k != "map_location"}  
    )


torch.load = cpu_load


from facial_emotion_recognition import EmotionRecognition 
import cv2


er = EmotionRecognition(device='cpu')


cam = cv2.VideoCapture(0)

while True:
    success, frame = cam.read()       
    if not success:
        break                         

    frame = er.recognise_emotion(frame, return_type='BGR')  
    cv2.imshow('frame', frame)        

    key = cv2.waitKey(1)
    if key == 27:                     
        break

cam.release()                         
cv2.destroyAllWindows()


