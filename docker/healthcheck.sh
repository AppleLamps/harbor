#!/usr/bin/env bash
# Harbor infrastructure health check
# Checks all services and reports status

set -euo pipefail

PASS="[OK]"
FAIL="[FAIL]"
all_healthy=true

check_service() {
    local name="$1"
    local cmd="$2"
    if eval "$cmd" > /dev/null 2>&1; then
        echo "  $PASS $name"
    else
        echo "  $FAIL $name"
        all_healthy=false
    fi
}

echo "Harbor Infrastructure Health Check"
echo "==================================="

# Docker Compose services
check_service "temporal-postgres (5432)" "docker compose -f docker/docker-compose.yml exec -T temporal-postgres pg_isready -U temporal"
check_service "harbor-postgres (5432)" "docker compose -f docker/docker-compose.yml exec -T harbor-postgres pg_isready -U harbor"
check_service "redis (6379)" "docker compose -f docker/docker-compose.yml exec -T redis redis-cli ping"
check_service "temporal-server (7233)" "docker compose -f docker/docker-compose.yml exec -T temporal-server temporal operator cluster health"
check_service "temporal-ui (8080)" "curl -sf http://localhost:8080 -o /dev/null"
check_service "jaeger (16686)" "curl -sf http://localhost:16686 -o /dev/null"

# Optional: Harbor dashboard (runs locally, not in Docker)
if curl -sf http://localhost:3000/health -o /dev/null 2>&1; then
    echo "  $PASS harbor-dashboard (3000)"
else
    echo "  [SKIP] harbor-dashboard (3000) — not running (start with: harbor dashboard)"
fi

echo ""
if $all_healthy; then
    echo "All services healthy."
    exit 0
else
    echo "Some services are unhealthy."
    exit 1
fi
