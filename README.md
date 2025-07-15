# Braille-eyes
A visual Augmentation system that relies maps obstacles in realtime and gives them 3d locational data for identification and avoidance without using eyes.
Meant for visually impaired individuals to be able to walk more freely.Sound was a white noise

First iteration
used MiDas depthmap with a greyscale to map contours and interpolate positional data from the hue value of the RGBH signal coming from the depthmap
used whitenoise audio with varied frequency and amplitude relative to the location of the obstacle
MiDaS, opencv,openal

Second iteration
used stereoscopy to determine distance of identified objects by yolo
used a beeping sound with varying frequency of beeps relative to the location of the obstacle
made for light weight systems like raspberry pi 3b
opencv,openal
wasnt very successful

Third iteration
planning to use depthcameras for faster depth approximation and more accurate results
