ENV_PATH := toolkit_agent_env.yaml

.PHONY: create update activate shell remove

create: 
	@echo ""
	@echo "==============================="
	@echo "Creating $(ENV_PATH) conda environment..."
	@echo "==============================="
	@echo ""
	conda env create -f $(ENV_PATH)

update:
	@echo ""
	@echo "==============================="
	@echo "Updating conda environment..."
	@echo "==============================="
	@echo ""
	conda env update -f $(ENV_PATH) --prune