
from django import forms
from .model_config import MODEL_CONFIG


class VehicleImageForm(forms.Form):
    image = forms.ImageField(
        label="Upload Vehicle Image",
        help_text="Select a JPG, JPEG, or PNG image."
    )

    model_name = forms.ChoiceField(
        label="Select Deep Learning Model",
        choices=[
            (key, config["name"])
            for key, config in MODEL_CONFIG.items()
        ]
    )

    def clean_image(self):
        image = self.cleaned_data["image"]

        # Maximum upload size: 5 MB
        if image.size > 5 * 1024 * 1024:
            raise forms.ValidationError(
                "Image size must not exceed 5 MB."
            )

        return image
