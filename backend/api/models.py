from django.db import models
class Document(models.Model):

    filename = models.CharField(max_length=255)
    page_count = models.IntegerField(default=0)
    uploaded_at = models.DateTimeField(auto_now_add=True)

def __str__(self):
    return self.filename
class Chunk(models.Model):

    document = models.ForeignKey(
    Document, on_delete=models.CASCADE, related_name="chunks"
)
page = models.IntegerField()
text = models.TextField()
embedding = models.JSONField()

def __str__(self):
    return f"{self.document.filename} - page {self.page}"
