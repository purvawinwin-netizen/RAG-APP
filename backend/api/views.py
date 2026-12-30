import json
from django.http import JsonResponse
from django.views.decorators.csrf import csrf_exempt


@csrf_exempt
def ask(request):
    if request.method != 'POST':
        return JsonResponse({'error': 'POST only'}, status=405)

    data = json.loads(request.body or '{}')
    question = data.get('question', '').strip()

    if not question:
        return JsonResponse({'error': 'No question given'}, status=400)

    return JsonResponse({
        'answer': 'The backend received your question: "' + question + '". Real answers come next.',
        'page': None,
    })
