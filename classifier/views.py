
import logging

from PIL import Image
from django.shortcuts import render
from django.http import JsonResponse
from django.core.files.storage import FileSystemStorage

from .predictor import predict_image
from .model_config import MODEL_CONFIG

logger = logging.getLogger(__name__)


def home(request):
    return render(request, 'classifier/home.html')


def upload_vehicle(request):

    if request.method != 'POST':
        return JsonResponse({
            'success': False,
            'error': 'Invalid request method.'
        }, status=405)

    image = request.FILES.get('vehicle_image')
    model_name = request.POST.get('model_name', 'resnet50')

    if not image:
        return JsonResponse({
            'success': False,
            'error': 'Please select a vehicle image.'
        }, status=400)

    if model_name not in MODEL_CONFIG:
        return JsonResponse({
            'success': False,
            'error': 'Invalid model selection.'
        }, status=400)

    allowed_extensions = ['jpg', 'jpeg', 'png', 'webp']
    extension = image.name.rsplit('.', 1)[-1].lower()

    if extension not in allowed_extensions:
        return JsonResponse({
            'success': False,
            'error': 'Only JPG, PNG and WEBP images are allowed.'
        }, status=400)

    if image.size > 5 * 1024 * 1024:
        return JsonResponse({
            'success': False,
            'error': 'Image size must be less than 5 MB.'
        }, status=400)

    try:
        # Run vehicle classification
        with Image.open(image) as pil_image:
            prediction = predict_image(pil_image, model_name)

        
         

        return JsonResponse({
            'success': True,
            'message': 'Vehicle classified successfully!',
             
            'vehicle_class': prediction['vehicle_class'],
            'confidence': prediction['confidence'],
            'model': prediction['model'],
        })

    except Exception:
        logger.exception('Vehicle classification failed.')

        return JsonResponse({
            'success': False,
            'error': 'Classification failed. Check the Django terminal for details.'
        }, status=500)
