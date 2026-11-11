.PHONY: up try test down
up:      ## train in a container, then serve on :8000
	docker compose up -d --build api
try:
	curl -s -X POST localhost:8000/triage/batch -H 'content-type: application/json' -d @examples/tickets.json | python3 -m json.tool
test:
	docker compose build train && docker compose run --rm tests
down:
	docker compose down
